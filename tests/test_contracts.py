from pathlib import Path

from mpm_ai.contracts import Adapter, ModelSpec, Options, Runtime, Unavailable


def test_adapter_contract(tmp_path: Path) -> None:
    # The service never exposes this test-only adapter.
    class Empty:
        def predict(self, payload: object, options: Options) -> list[object]:
            return []

        def close(self) -> None:
            pass

    def load(directory: Path, runtime: Runtime) -> Empty:
        return Empty()

    spec = ModelSpec("facial-recognition", "fixture", "r1", "rgb-v1", 512, "l2")
    adapter = Adapter(spec, load)
    assert adapter.spec == spec
    assert not Unavailable().ready(spec)
