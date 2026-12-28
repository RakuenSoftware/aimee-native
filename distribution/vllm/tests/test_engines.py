"""Unit tests for the shared EngineClient interface and engine registry."""
import json
import pathlib
import tempfile
import unittest

from aimee_vllm.cli import command
from aimee_vllm.engines import (
    ENGINES,
    EngineClient,
    LlamaCppEngine,
    PrefixCacheEngineClient,
    RadianceEngine,
    SUPPORTED_MODELS,
    SmoothinferEngine,
    VllmEngine,
    engine_for_subcommand,
    enrolled_subcommands,
    get_engine,
    register_engine,
)


class _DummyEngine(EngineClient):
    name = 'dummy-test-engine'
    subcommands = ('serve-dummy',)

    def build_command(self, config_path, config, plugin_name):
        return ['dummy-server', '--model', config['model']], {'DUMMY_PLUGIN': plugin_name}


class EngineRegistryTests(unittest.TestCase):
    def test_builtin_vllm_and_radiance_engines_are_registered(self):
        self.assertIsInstance(get_engine('vllm'), VllmEngine)
        self.assertIsInstance(get_engine('radiance'), RadianceEngine)
        self.assertIsInstance(get_engine('smoothinfer'), SmoothinferEngine)
        self.assertIsInstance(get_engine('llamacpp'), LlamaCppEngine)
        for name, subcmd in (
            ('sglang', 'serve-sglang'),
            ('mlx', 'serve-mlx'),
            ('strata', 'serve-strata'),
            ('basalt', 'serve-basalt'),
        ):
            eng = get_engine(name)
            self.assertIsInstance(eng, PrefixCacheEngineClient)
            self.assertIs(engine_for_subcommand(subcmd), eng)
            self.assertIn(subcmd, enrolled_subcommands())
        self.assertIs(engine_for_subcommand('serve'), get_engine('vllm'))
        self.assertIs(engine_for_subcommand('serve-radiance'), get_engine('radiance'))
        self.assertIs(engine_for_subcommand('serve-smoothinfer'), get_engine('smoothinfer'))
        self.assertIs(engine_for_subcommand('serve-llamacpp'), get_engine('llamacpp'))
        self.assertIn('connect-aimee', enrolled_subcommands())
        self.assertIn('serve', enrolled_subcommands())
        self.assertIn('serve-radiance', enrolled_subcommands())
        self.assertIn('serve-smoothinfer', enrolled_subcommands())
        self.assertIn('serve-llamacpp', enrolled_subcommands())
        self.assertEqual(len(SUPPORTED_MODELS), 17)
        self.assertIn('inkling-2-mini', SUPPORTED_MODELS)
        for model in (
            'deepseek-v3', 'deepseek-v3.2', 'deepseek-v4-flash', 'deepseek-v4-pro',
            'minimax-m3.1-flash', 'minimax-m4', 'glm-5.3-flash', 'glm-5.4',
        ):
            self.assertIn(model, SUPPORTED_MODELS)

    def test_prefix_cache_engines_build_commands_for_all_supported_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'serving.json'
            for name, subcmd, default_url in (
                ('sglang', 'serve-sglang', 'http://127.0.0.1:30000'),
                ('mlx', 'serve-mlx', 'http://127.0.0.1:8080'),
                ('strata', 'serve-strata', 'http://127.0.0.1:8080'),
                ('basalt', 'serve-basalt', 'http://127.0.0.1:8080'),
            ):
                for adapter in SUPPORTED_MODELS:
                    path.write_text(json.dumps({
                        'engine': name,
                        'adapter': adapter,
                        name: {'store': 'all', 'limit_tokens': 4096, 'warm_on_cold': False},
                    }))
                    args, _ = command(path)
                    self.assertEqual(args[:2], ['aimee-native', subcmd])
                    self.assertEqual(args[args.index('--upstream-url') + 1], default_url)
                    self.assertIn('--no-warm-on-cold', args)
                    self.assertEqual(args[args.index('--model') + 1], adapter)

    def test_llamacpp_engine_builds_command_for_all_supported_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'serving.json'
            for adapter in SUPPORTED_MODELS:
                path.write_text(json.dumps({
                    'engine': 'llamacpp',
                    'adapter': adapter,
                    'llamacpp': {
                        'listen': '127.0.0.1:8001',
                        'llamacpp_url': 'http://127.0.0.1:8080',
                        'slot_id': 1,
                        'slot_save_dir': '/var/lib/aimee-native/slots',
                        'store': 'all',
                        'limit_tokens': 4096,
                    },
                }))
                args, _ = command(path)
                self.assertEqual(args[:2], ['aimee-native', 'serve-llamacpp'])
                self.assertEqual(args[args.index('--slot-id') + 1], '1')
                self.assertEqual(args[args.index('--slot-save-dir') + 1], '/var/lib/aimee-native/slots')
                self.assertEqual(args[args.index('--model') + 1], adapter)

    def test_radiance_engine_builds_command_for_all_supported_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'serving.json'
            for adapter in SUPPORTED_MODELS:
                path.write_text(json.dumps({
                    'engine': 'radiance',
                    'adapter': adapter,
                    'radiance': {
                        'listen': '127.0.0.1:8001',
                        'radiance_url': 'http://127.0.0.1:8000',
                        'store': 'all',
                        'limit_tokens': 4096,
                    },
                }))
                args, _ = command(path)
                self.assertEqual(args[:2], ['aimee-native', 'serve-radiance'])
                self.assertEqual(args[args.index('--model') + 1], adapter)
                self.assertEqual(args[args.index('--limit-tokens') + 1], '4096')

    def test_smoothinfer_engine_builds_command_for_all_supported_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'serving.json'
            for adapter in SUPPORTED_MODELS:
                path.write_text(json.dumps({
                    'engine': 'smoothinfer',
                    'adapter': adapter,
                    'smoothinfer': {
                        'listen': '127.0.0.1:8001',
                        'smoothinfer_url': 'http://127.0.0.1:8080',
                        'store': 'all',
                        'limit_tokens': 4096,
                    },
                }))
                args, _ = command(path)
                self.assertEqual(args[:2], ['aimee-native', 'serve-smoothinfer'])
                self.assertEqual(args[args.index('--smoothinfer-url') + 1], 'http://127.0.0.1:8080')
                self.assertEqual(args[args.index('--model') + 1], adapter)
                self.assertEqual(args[args.index('--limit-tokens') + 1], '4096')

    def test_custom_engine_plugs_into_cli_without_modifying_plugins(self):
        dummy = _DummyEngine()
        register_engine(dummy)
        self.addCleanup(lambda: ENGINES.pop(dummy.name, None))
        self.assertIs(engine_for_subcommand('serve-dummy'), dummy)
        self.assertIn('serve-dummy', enrolled_subcommands())
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / 'serving.json'
            path.write_text(json.dumps({
                'engine': dummy.name,
                'adapter': 'gemma4-12b',
                'model': '/models/gemma4-12b',
            }))
            args, env = command(path)
            self.assertEqual(args, ['dummy-server', '--model', '/models/gemma4-12b'])
            self.assertEqual(env['DUMMY_PLUGIN'], 'aimee_native')


if __name__ == '__main__':
    unittest.main()
