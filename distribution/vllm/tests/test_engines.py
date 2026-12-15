"""Unit tests for the shared EngineClient interface and engine registry."""
import json
import pathlib
import tempfile
import unittest

from aimee_vllm.cli import command
from aimee_vllm.engines import (
    ENGINES,
    EngineClient,
    RadianceEngine,
    SUPPORTED_MODELS,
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
        self.assertIs(engine_for_subcommand('serve'), get_engine('vllm'))
        self.assertIs(engine_for_subcommand('serve-radiance'), get_engine('radiance'))
        self.assertIn('connect-aimee', enrolled_subcommands())
        self.assertIn('serve', enrolled_subcommands())
        self.assertIn('serve-radiance', enrolled_subcommands())
        self.assertEqual(len(SUPPORTED_MODELS), 6)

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
