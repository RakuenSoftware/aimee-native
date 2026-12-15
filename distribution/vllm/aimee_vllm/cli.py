"""Single-command serving dispatcher backed by the shared EngineClient interface."""
import argparse
import json
import os
from pathlib import Path
import sys

from .engines import SUPPORTED_MODELS, engine_for_subcommand, enrolled_subcommands, get_engine


def command(config_path):
    path = Path(config_path).resolve()
    config = json.loads(path.read_text())
    from ._model import BOUND_ADAPTER, PLUGIN_NAME
    if BOUND_ADAPTER is not None:
        config.setdefault("library", str(Path(__file__).parent / "native/libaimee_native.so"))
        if config.get("adapter", BOUND_ADAPTER) != BOUND_ADAPTER:
            raise ValueError("this plugin belongs to a different model")
        config["adapter"] = BOUND_ADAPTER
    if config.get("adapter") not in SUPPORTED_MODELS:
        raise ValueError("select the dedicated model plugin")
    engine = get_engine(config.get("engine", "vllm"))
    return engine.build_command(path, config, PLUGIN_NAME)


def main():
    arguments = sys.argv[1:]
    if arguments[:1] == ['--root']:
        arguments = arguments[2:]
    if arguments[:1] and arguments[0] in enrolled_subcommands():
        from ._model import BOUND_ADAPTER
        if BOUND_ADAPTER is None:
            raise RuntimeError('use the installed model plugin command')
        contract = Path(__file__).parent / 'native/adapter.json'
        engine = engine_for_subcommand(arguments[0])
        if engine is not None:
            engine.exec_enrolled(sys.argv[1:], contract)
        else:
            get_engine('vllm').exec_enrolled(sys.argv[1:], contract)
        return
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    options = parser.parse_args()
    args, env = command(options.config)
    from ._model import BOUND_ADAPTER
    if BOUND_ADAPTER is not None:
        config = json.loads(Path(options.config).read_bytes())
        config.setdefault("adapter", BOUND_ADAPTER)
        config.setdefault("library", str(Path(__file__).parent / "native/libaimee_native.so"))
        from .model_adapter import ModelAdapter
        ModelAdapter(config)
        import tempfile
        descriptor, runtime = tempfile.mkstemp(prefix=BOUND_ADAPTER + "-", suffix=".json")
        with os.fdopen(descriptor, "w") as stream:
            json.dump(config, stream)
        import atexit
        atexit.register(lambda: Path(runtime).unlink(missing_ok=True))
        env["AIMEE_VLLM_CONFIG"] = runtime
    os.environ.update(env)
    sys.argv = args
    from vllm.entrypoints.cli.main import main as serve
    serve()


if __name__ == '__main__':
    main()
