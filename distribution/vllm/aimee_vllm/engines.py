"""Standard inference-engine client interface and registry for Aimee Native.

All dedicated model plugins (`aimee-gemma4-*`, `aimee-qwen*`) consume this
shared module through `aimee_native_runtime.engines`. Adding a new inference
engine requires implementing :class:`EngineClient` and registering it here
(plus its Rust counterpart in `distribution/launcher/src/engine/`), with zero
code duplicated across model plugins.
"""
from abc import ABC, abstractmethod
import json
import math
import os
from pathlib import Path
import sys

# Canonical model catalog shared across dev/unbound mode and release tooling:
# adapter_id -> (python_package, rust_abi_symbol)
SUPPORTED_MODELS = {
    'gemma4-e2b': ('aimee_gemma4_e2b', 'aimee_gemma4_e2b_adapter'),
    'gemma4-e4b': ('aimee_gemma4_e4b', 'aimee_gemma4_e4b_adapter'),
    'gemma4-12b': ('aimee_gemma4_12b', 'aimee_gemma4_12b_adapter'),
    'gemma4-26b': ('aimee_gemma4_26b', 'aimee_gemma4_26b_adapter'),
    'qwen3-8-27b': ('aimee_qwen3_8_27b', 'aimee_qwen3_8_27b_adapter'),
    'qwen4-35b-a3b': ('aimee_qwen4_35b_a3b', 'aimee_qwen4_35b_a3b_adapter'),
    'muse-glimmer-1.5-30b': ('aimee_muse_glimmer_1_5_30b', 'aimee_muse_glimmer_1_5_30b_adapter'),
    'nemochonk-nano-95b': ('aimee_nemochonk_nano_95b', 'aimee_nemochonk_nano_95b_adapter'),
    'inkling-2-mini': ('aimee_inkling_2_mini', 'aimee_inkling_2_mini_adapter'),
    'deepseek-v3': ('aimee_deepseek_v3', 'aimee_deepseek_v3_adapter'),
    'deepseek-v3.2': ('aimee_deepseek_v3_2', 'aimee_deepseek_v3_2_adapter'),
    'deepseek-v4-flash': ('aimee_deepseek_v4_flash', 'aimee_deepseek_v4_flash_adapter'),
    'deepseek-v4-pro': ('aimee_deepseek_v4_pro', 'aimee_deepseek_v4_pro_adapter'),
    'minimax-m3.1-flash': ('aimee_minimax_m3_1_flash', 'aimee_minimax_m3_1_flash_adapter'),
    'minimax-m4': ('aimee_minimax_m4', 'aimee_minimax_m4_adapter'),
    'glm-5.3-flash': ('aimee_glm_5_3_flash', 'aimee_glm_5_3_flash_adapter'),
    'glm-5.4': ('aimee_glm_5_4', 'aimee_glm_5_4_adapter'),
}


class EngineClient(ABC):
    """Base interface implemented by every inference-engine backend."""

    name: str = ''
    subcommands: tuple[str, ...] = ()

    @abstractmethod
    def build_command(self, config_path: Path, config: dict, plugin_name: str) -> tuple[list[str], dict[str, str]]:
        """Validate serving config and return `(argv, env)` for direct launch."""

    def exec_enrolled(self, argv: list[str], contract_path: Path) -> None:
        """Hand off an enrolled subcommand to the shared Rust `aimee-model-client`."""
        from importlib.resources import files
        client = files('aimee_native_runtime').joinpath('native/aimee-model-client')
        os.environ['AIMEE_VLLM_PYTHON'] = sys.executable
        os.environ['AIMEE_NATIVE_PLUGIN_CONTRACT'] = str(contract_path)
        os.execv(str(client), [str(client), *argv])


class VllmEngine(EngineClient):
    """Unmodified pinned vLLM serving backend."""

    name = 'vllm'
    subcommands = ('serve',)

    def build_command(self, config_path: Path, config: dict, plugin_name: str) -> tuple[list[str], dict[str, str]]:
        # One serving instance is one approved recipient boundary. Do not expose it
        # directly as a multi-tenant selection/authorization service.
        for key in ('model', 'library', 'catalog', 'recipient', 'host_memory_budget'):
            if key not in config:
                raise ValueError(f'missing configuration field: {key}')
        serve = config.get('serve', {})
        if config.get('offline_prefix_capture'):
            raise ValueError('offline prefix capture cannot expose an HTTP service')
        quantization = config.get('quantization')
        if quantization is not None and (quantization != 'fp8' or config.get('gguf_weights')):
            raise ValueError('supported serving quantization is fp8 without GGUF')
        prefix_caching = serve.get('enable_prefix_caching', False)
        if type(prefix_caching) is not bool:
            raise ValueError('enable_prefix_caching must be a boolean')
        async_scheduling = serve.get('async_scheduling', False)
        if type(async_scheduling) is not bool:
            raise ValueError('async_scheduling must be a boolean')
        model_compilation = serve.get('enable_model_compilation', False)
        if type(model_compilation) is not bool:
            raise ValueError('enable_model_compilation must be a boolean')
        v2_runner = serve.get('v2_model_runner', False)
        if type(v2_runner) is not bool:
            raise ValueError('v2_model_runner must be a boolean')
        piecewise_graphs = serve.get('enable_piecewise_graphs', False)
        hybrid = config.get('enable_hybrid_native', False)
        if type(hybrid) is not bool:
            raise ValueError('enable_hybrid_native must be a boolean')
        revision = config.get('model_revision')
        if hybrid and (not isinstance(revision, str) or len(revision) < 40 or any(c not in '0123456789abcdef' for c in revision)):
            raise ValueError('hybrid serving requires an immutable model_revision')
        if hybrid and any((prefix_caching, async_scheduling, model_compilation, v2_runner, piecewise_graphs)):
            raise ValueError('complete hybrid native serving requires eager synchronous V1 without prefix caching')
        if hybrid and config.get('gguf_weights'):
            from .precision import runtime_profile
            runtime_profile(config)
        offload = serve.get('cpu_offload_gb', 0)
        pinned_offload = serve.get('cpu_offload_pinned_memory', True)
        disable_uva = serve.get('cpu_offload_disable_uva', False)
        if type(disable_uva) is not bool:
            raise ValueError('cpu_offload_disable_uva must be a boolean')
        if type(pinned_offload) is not bool:
            raise ValueError('cpu_offload_pinned_memory must be a boolean')
        if type(offload) not in (int, float) or not math.isfinite(offload) or offload < 0:
            raise ValueError('cpu_offload_gb must be finite and nonnegative')
        if type(piecewise_graphs) is not bool:
            raise ValueError('enable_piecewise_graphs must be a boolean')
        if piecewise_graphs and not model_compilation:
            raise ValueError('piecewise graphs require model compilation')
        args = [
            'vllm', 'serve', config['model'],
            '--host', serve.get('host', '127.0.0.1'),
            '--port', str(serve.get('port', 8000)),
            '--dtype', 'bfloat16',
            '--tensor-parallel-size', str(serve.get('tensor_parallel_size', 1)),
            '--max-model-len', str(serve.get('max_model_len', 2048)),
            '--max-num-seqs', str(serve.get('max_num_seqs', 4)),
            '--max-num-batched-tokens', str(serve.get('max_num_batched_tokens', 256)),
            '--gpu-memory-utilization', str(serve.get('gpu_memory_utilization', .75)),
            '--middleware', 'aimee_vllm.admission.NativeAdmission',
            '--enable-prefix-caching' if prefix_caching else '--no-enable-prefix-caching',
            '--async-scheduling' if async_scheduling else '--no-async-scheduling',
            '--disable-custom-all-reduce',
            '--worker-cls', 'aimee_vllm.worker.AimeeWorker',
            '--attention-config', '{"backend":"CUSTOM"}',
            '--limit-mm-per-prompt', '{"image":0,"audio":0,"video":0}',
        ]
        if quantization is not None:
            args += ['--quantization', quantization]
        blocks = serve.get('num_gpu_blocks_override')
        if blocks is not None:
            if type(blocks) is not int or blocks <= 0:
                raise ValueError('num_gpu_blocks_override must be positive')
            args += ['--num-gpu-blocks-override', str(blocks)]
        if offload:
            args += ['--cpu-offload-gb', str(offload)]
        offload_params = serve.get('cpu_offload_params')
        if offload_params is None and hybrid and offload:
            offload_params = [
                'gate_up_proj.weight', 'down_proj.weight', 'in_proj_qkvz.weight',
                'in_proj_ba.weight', 'out_proj.weight', 'qkv_proj.weight', 'o_proj.weight',
                'w13_weight', 'w2_weight',
            ]
        if offload_params is not None:
            if not isinstance(offload_params, list) or not offload_params or any(not isinstance(p, str) or not p for p in offload_params):
                raise ValueError('cpu_offload_params must be nonempty parameter names')
            args += ['--cpu-offload-params', *offload_params]
        if hybrid:
            args += ['--mamba-ssm-cache-dtype', 'float32']
        gdn = serve.get('gdn_prefill_backend', 'triton' if hybrid else None)
        if gdn is not None:
            if gdn not in ('auto', 'triton', 'flashinfer'):
                raise ValueError('unsupported gdn_prefill_backend')
            args += ['--additional-config', json.dumps({'gdn_prefill_backend': gdn})]
        if model_compilation:
            # Piecewise graphs capture compiled model segments while native
            # attention remains an eager graph break with dynamic pointer tables.
            mode = 'PIECEWISE' if piecewise_graphs else 'NONE'
            args += ['--compilation-config', json.dumps({'mode': 3, 'cudagraph_mode': mode})]
        else:
            args += ['--enforce-eager']
        env = {
            'AIMEE_VLLM_CONFIG': str(config_path),
            'VLLM_USE_V2_MODEL_RUNNER': '1' if v2_runner else '0',
            'VLLM_PLUGINS': plugin_name,
            'VLLM_ROCM_USE_AITER': '0',
            'AIMEE_GGUF_ENABLE': '0',
        }
        sampler = serve.get('flashinfer_sampler')
        if sampler is not None:
            if type(sampler) is not bool:
                raise ValueError('flashinfer_sampler must be a boolean')
            env['VLLM_USE_FLASHINFER_SAMPLER'] = '1' if sampler else '0'
        if offload and not pinned_offload:
            env['VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY'] = '1'
            env['VLLM_WEIGHT_OFFLOADING_DISABLE_UVA'] = '1'
        if offload and disable_uva:
            env['VLLM_WEIGHT_OFFLOADING_DISABLE_UVA'] = '1'
        if config.get('gguf_weights'):
            loader = {'gguf_weights': config['gguf_weights']}
            if hybrid:
                loader['gguf_weights_sha256'] = config['gguf_weights_sha256']
            if config.get('mm_proj'):
                loader['mm_proj'] = config['mm_proj']
            backend = config.get('gguf_matrix_backend')
            if backend is None:
                backend = 'triton'
            if backend not in ('cuda', 'triton'):
                raise ValueError('unsupported GGUF matrix backend')
            env['VLLM_GGUF_USE_CUDA'] = '0' if backend == 'triton' else '1'
            args += [
                '--model-loader-extra-config', json.dumps(loader),
                '--load-format', 'aimee_gguf_unified',
                '--quantization', 'gguf',
            ]
            env['AIMEE_GGUF_ENABLE'] = '1'
        else:
            model_dir = Path(config['model'])
            if model_dir.is_dir() and not (model_dir / 'config.json').is_file() and (model_dir / 'params.json').is_file():
                args += ['--config-format', 'mistral', '--load-format', 'mistral', '--tokenizer-mode', 'mistral']
        return args, env


class BridgeEngineClient(EngineClient):
    """Shared base for OpenAI HTTP bridge engines launched via `aimee-native`."""

    url_flag: str = '--upstream-url'
    url_key: str = 'upstream_url'
    default_url: str = 'http://127.0.0.1:8080'

    def extra_args(self, section: dict) -> list[str]:
        return []

    def build_command(self, config_path: Path, config: dict, plugin_name: str) -> tuple[list[str], dict[str, str]]:
        section = config.get(self.name, {})
        if not isinstance(section, dict):
            raise ValueError(f'{self.name} configuration must be an object')
        listen = section.get('listen', '127.0.0.1:8001')
        upstream_url = section.get(self.url_key, self.default_url)
        model = section.get('model') or config.get('model') or config.get('adapter')
        store = section.get('store', config.get('memory_store', 'all'))
        limit_tokens = section.get('limit_tokens', config.get('max_memory_tokens', 6144))
        if store not in ('user', 'kb', 'all'):
            raise ValueError(f'unsupported memory store: {store}')
        if type(limit_tokens) is not int or not 64 <= limit_tokens <= 8192:
            raise ValueError('limit_tokens must be an integer between 64 and 8192')
        args = [
            'aimee-native', self.subcommands[0],
            '--listen', str(listen),
            self.url_flag, str(upstream_url),
            '--store', store,
            '--limit-tokens', str(limit_tokens),
            *self.extra_args(section),
        ]
        if model:
            args += ['--model', str(model)]
        return args, {'AIMEE_VLLM_CONFIG': str(config_path), 'VLLM_PLUGINS': plugin_name}


class RadianceEngine(BridgeEngineClient):
    """Radiance native-bank HTTP bridge backend."""

    name = 'radiance'
    subcommands = ('serve-radiance',)
    url_flag = '--radiance-url'
    url_key = 'radiance_url'
    default_url = 'http://127.0.0.1:8000'


class SmoothinferEngine(BridgeEngineClient):
    """Smoothinfer heterogeneous native-bank HTTP bridge backend."""

    name = 'smoothinfer'
    subcommands = ('serve-smoothinfer',)
    url_flag = '--smoothinfer-url'
    url_key = 'smoothinfer_url'
    default_url = 'http://127.0.0.1:8080'


class LlamaCppEngine(BridgeEngineClient):
    """Unmodified `llama.cpp` (`llama-server`) slot save/restore bridge backend."""

    name = 'llamacpp'
    subcommands = ('serve-llamacpp',)
    url_flag = '--llamacpp-url'
    url_key = 'llamacpp_url'
    default_url = 'http://127.0.0.1:8080'

    def extra_args(self, section: dict) -> list[str]:
        slot_id = section.get('slot_id', 0)
        if type(slot_id) is not int or slot_id < 0:
            raise ValueError('slot_id must be a non-negative integer')
        args = ['--slot-id', str(slot_id)]
        slot_save_dir = section.get('slot_save_dir')
        if slot_save_dir:
            args += ['--slot-save-dir', str(slot_save_dir)]
        return args


class PrefixCacheEngineClient(BridgeEngineClient):
    """Composable EngineClient for automatic prefix-caching OpenAI engines
    (SGLang, MLX, Strata, and Basalt)."""

    def __init__(self, name: str, subcommand: str, default_upstream_url: str):
        self.name = name
        self.subcommands = (subcommand,)
        self.default_url = default_upstream_url

    def extra_args(self, section: dict) -> list[str]:
        warm_on_cold = section.get('warm_on_cold', True)
        if type(warm_on_cold) is not bool:
            raise ValueError('warm_on_cold must be a boolean')
        return [] if warm_on_cold else ['--no-warm-on-cold']


ENGINES: dict[str, EngineClient] = {}


def register_engine(engine: EngineClient) -> None:
    if not engine.name:
        raise ValueError('engine must define a non-empty name')
    ENGINES[engine.name] = engine


def get_engine(name: str) -> EngineClient:
    engine = ENGINES.get(name)
    if engine is None:
        raise ValueError(f'unsupported inference engine: {name}')
    return engine


def engine_for_subcommand(subcommand: str) -> EngineClient | None:
    for engine in ENGINES.values():
        if subcommand in engine.subcommands:
            return engine
    return None


def enrolled_subcommands() -> tuple[str, ...]:
    commands = ['connect-aimee']
    for engine in ENGINES.values():
        commands.extend(engine.subcommands)
    return tuple(commands)


register_engine(VllmEngine())
register_engine(RadianceEngine())
register_engine(SmoothinferEngine())
register_engine(LlamaCppEngine())
register_engine(PrefixCacheEngineClient('sglang', 'serve-sglang', 'http://127.0.0.1:30000'))
register_engine(PrefixCacheEngineClient('mlx', 'serve-mlx', 'http://127.0.0.1:8080'))
register_engine(PrefixCacheEngineClient('strata', 'serve-strata', 'http://127.0.0.1:8080'))
register_engine(PrefixCacheEngineClient('basalt', 'serve-basalt', 'http://127.0.0.1:8080'))
