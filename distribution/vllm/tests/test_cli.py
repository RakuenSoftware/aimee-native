import json,pathlib,tempfile,unittest
from aimee_vllm.cli import command
class CliTests(unittest.TestCase):
    def test_hybrid_profile_requires_supported_runner_and_accepts_cpu_offload(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/'serving.json'
            base={'adapter':'qwen3-8-27b','model':'/models/qwen','library':'/lib/native.so','catalog':'/memory/catalog.json',
                  'recipient':'fixture','host_memory_budget':1024,'enable_hybrid_native':True,'model_revision':'a'*40}
            path.write_text(json.dumps(dict(base,serve={'cpu_offload_gb':40})))
            invalid=dict(base);invalid.pop('model_revision')
            path.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError,'model_revision'):command(path)
            path.write_text(json.dumps(dict(base,serve={'cpu_offload_gb':40})))
            args,_=command(path)
            self.assertEqual(args[args.index('--cpu-offload-gb')+1],'40')
            self.assertIn('in_proj_qkvz.weight',args)
            self.assertIn('w13_weight',args)
            self.assertIn('w2_weight',args)
            self.assertNotIn('conv1d.weight',args)
            self.assertNotIn('A_log',args)
            self.assertEqual(args[args.index('--mamba-ssm-cache-dtype')+1],'float32')
            self.assertIn('--enforce-eager',args)
            self.assertEqual(json.loads(args[args.index('--additional-config')+1]),{'gdn_prefill_backend':'triton'})
            path.write_text(json.dumps(dict(base,serve={'cpu_offload_gb':44,'cpu_offload_pinned_memory':False,'flashinfer_sampler':False})))
            _,env=command(path)
            self.assertEqual(env['VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY'],'1')
            self.assertEqual(env['VLLM_WEIGHT_OFFLOADING_DISABLE_UVA'],'1')
            self.assertEqual(env['VLLM_USE_FLASHINFER_SAMPLER'],'0')
            path.write_text(json.dumps(dict(base,serve={'cpu_offload_gb':18,'cpu_offload_pinned_memory':True,'cpu_offload_disable_uva':True})))
            _,env=command(path)
            self.assertEqual(env['VLLM_WEIGHT_OFFLOADING_DISABLE_UVA'],'1')
            self.assertNotIn('VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY',env)
            for key in ('enable_prefix_caching','async_scheduling','enable_model_compilation','enable_piecewise_graphs','v2_model_runner'):
                path.write_text(json.dumps(dict(base,serve={key:True})))
                with self.assertRaisesRegex(ValueError,'hybrid'):command(path)
            for value in (True,-1,float('inf'),float('nan'),'40'):
                path.write_text(json.dumps(dict(base,serve={'cpu_offload_gb':value})))
                with self.assertRaisesRegex(ValueError,'cpu_offload'):command(path)
            path.write_text(json.dumps(dict(base,gguf_weights='/models/qwen.gguf')))
            with self.assertRaisesRegex(ValueError,'bound Q4_K_M'):command(path)

    def test_hybrid_q4_uses_checksum_bound_loader_with_no_cpu_offload(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda: (11, 0)))
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(sys.modules, {'torch': fake_torch}), \
                patch('aimee_vllm.precision.importlib.metadata.version', return_value='fixture-runtime'):
            path=pathlib.Path(directory)/'config.json'
            config={'adapter':'qwen3-8-27b','model':'model','library':'library','catalog':'catalog','recipient':'fixture',
                    'host_memory_budget':1024,'enable_hybrid_native':True,'model_revision':'a'*40,
                    'gguf_weights':'/checkpoint.gguf','gguf_weights_sha256':'b'*64,'gguf_weight_profile':'Q4_K_M'}
            path.write_text(json.dumps(config));args,env=command(path)
            self.assertNotIn('--cpu-offload-gb',args)
            self.assertEqual(json.loads(args[args.index('--model-loader-extra-config')+1]),
                             {'gguf_weights':'/checkpoint.gguf','gguf_weights_sha256':'b'*64})
            self.assertEqual(args[args.index('--quantization')+1],'gguf')
            self.assertEqual(env['VLLM_GGUF_USE_CUDA'],'0')

    def test_quantization_is_explicit_and_offline_capture_cannot_serve_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/'serving.json'
            base={'adapter':'qwen3-8-27b','model':'model','library':'library','catalog':'catalog','recipient':'recipient','host_memory_budget':1024}
            path.write_text(json.dumps(dict(base,quantization='fp8')))
            args,_=command(path)
            self.assertEqual(args[args.index('--quantization')+1],'fp8')
            for extra in ({'quantization':'int8'},{'quantization':'fp8','gguf_weights':'weights'},{'offline_prefix_capture':True}):
                path.write_text(json.dumps(dict(base,**extra)))
                with self.assertRaises(ValueError):command(path)

    def test_gguf_uses_registered_loader_options_without_upstream_patching_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/'serving.json'
            path.write_text(json.dumps({'adapter':'qwen3-8-27b','model':'/models/gemma','library':'/lib/native.so','catalog':'/memory/catalog.json','recipient':'fixture','host_memory_budget':1024,'gguf_weights':'/models/gemma.gguf'}))
            args,env=command(path)
        self.assertNotIn('--model-weights',args)
        self.assertEqual(json.loads(args[args.index('--model-loader-extra-config')+1]),{'gguf_weights':'/models/gemma.gguf'})
        self.assertEqual(env['VLLM_PLUGINS'],'aimee_native')
        self.assertEqual(env['AIMEE_GGUF_ENABLE'],'1')
        self.assertEqual(env['VLLM_GGUF_USE_CUDA'],'0')
        self.assertEqual(args[args.index('--load-format')+1],'aimee_gguf_unified')

    def test_signed_larger_model_options_reach_upstream_plugin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/'serving.json'
            base={'adapter':'qwen3-8-27b','model':'/models/qwen','library':'/lib/native.so','catalog':'/memory/catalog.json','recipient':'fixture','host_memory_budget':1024,'gguf_weights':'/models/qwen.gguf'}
            for backend,expected in [('cuda','1'),('triton','0')]:
                path.write_text(json.dumps(dict(base,gguf_matrix_backend=backend,mm_proj='/models/projector.gguf')))
                args,env=command(path)
                loader=json.loads(args[args.index('--model-loader-extra-config')+1])
                self.assertEqual(loader,{'gguf_weights':'/models/qwen.gguf','mm_proj':'/models/projector.gguf'})
                self.assertEqual(env['VLLM_GGUF_USE_CUDA'],expected)
            path.write_text(json.dumps(dict(base,gguf_matrix_backend='typo')))
            with self.assertRaisesRegex(ValueError,'unsupported GGUF'):
                command(path)

    def test_memory_aware_prefix_and_async_flags_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/'serving.json'
            base={'adapter':'qwen3-8-27b','model':'/models/gemma','library':'/lib/native.so','catalog':'/memory/catalog.json',
                  'recipient':'fixture','host_memory_budget':1024}
            path.write_text(json.dumps(dict(base,serve={'enable_prefix_caching':True,'async_scheduling':True,'enable_model_compilation':True,'enable_piecewise_graphs':True})))
            args,env=command(path)
            self.assertIn('--enable-prefix-caching',args)
            self.assertIn('--async-scheduling',args)
            self.assertNotIn('--no-enable-prefix-caching',args)
            self.assertNotIn('--no-async-scheduling',args)
            self.assertNotIn('--enforce-eager',args)
            self.assertEqual(json.loads(args[args.index('--compilation-config')+1]),{'mode':3,'cudagraph_mode':'PIECEWISE'})
            self.assertEqual(env['VLLM_USE_V2_MODEL_RUNNER'],'0')
            for key in ('enable_prefix_caching','async_scheduling','enable_model_compilation','enable_piecewise_graphs','v2_model_runner'):
                path.write_text(json.dumps(dict(base,serve={key:'true'})))
                with self.assertRaisesRegex(ValueError,'must be a boolean'):
                    command(path)
            path.write_text(json.dumps(dict(base,serve={'enable_piecewise_graphs':True})))
            with self.assertRaisesRegex(ValueError,'require model compilation'):
                command(path)
            path.write_text(json.dumps(dict(base,serve={'v2_model_runner':True})))
            _,env=command(path)
            self.assertEqual(env['VLLM_USE_V2_MODEL_RUNNER'],'1')

    def test_all_eight_supported_model_adapters_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=pathlib.Path(tmp)/'serving.json'
            for adapter in (
                'gemma4-e2b','gemma4-e4b','gemma4-12b','gemma4-26b',
                'qwen3-8-27b','qwen4-35b-a3b','muse-glimmer-1.5-30b','nemochonk-nano-95b',
                'inkling-2-mini','deepseek-v3','deepseek-v3.2','deepseek-v4-flash','deepseek-v4-pro',
                'minimax-m3.1-flash','minimax-m4','glm-5.3-flash','glm-5.4',
            ):
                cfg={'adapter':adapter,'model':'/models/'+adapter,'library':'/lib/native.so',
                     'catalog':'/memory/catalog.json','recipient':'fixture','host_memory_budget':1024}
                if adapter.startswith(('qwen', 'nemochonk', 'glm-5.3')):
                    cfg.update({'enable_hybrid_native':True,'model_revision':'a'*40})
                path.write_text(json.dumps(cfg))
                args,_=command(path)
                self.assertEqual(args[:3],['vllm','serve','/models/'+adapter])
            mistral_dir = pathlib.Path(tmp) / 'nemochonk-ckpt'
            mistral_dir.mkdir()
            (mistral_dir / 'params.json').write_text('{}')
            path.write_text(json.dumps({
                'adapter':'nemochonk-nano-95b','model':str(mistral_dir),'library':'/lib/native.so',
                'catalog':'/memory/catalog.json','recipient':'fixture','host_memory_budget':1024,
                'enable_hybrid_native':True,'model_revision':'a'*40,
            }))
            args,_=command(path)
            self.assertIn('--config-format', args)
            self.assertEqual(args[args.index('--config-format')+1], 'mistral')
            self.assertEqual(args[args.index('--tokenizer-mode')+1], 'mistral')
            path.write_text(json.dumps({'adapter':'unknown-model','model':'/models/x','library':'/lib/native.so',
                                        'catalog':'/memory/catalog.json','recipient':'fixture','host_memory_budget':1024}))
            with self.assertRaisesRegex(ValueError,'dedicated model plugin'):
                command(path)
