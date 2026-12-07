import json
import traceback

import omni.kit.app


result = {
    "warp_imported": False,
    "cuda_device": False,
    "kernel_output": None,
    "kernel_pass": False,
}

try:
    import warp as wp

    result["warp_imported"] = True
    wp.init()
    result["cuda_device"] = bool(wp.is_cuda_available())

    @wp.kernel
    def add_one(src: wp.array(dtype=wp.float32), dst: wp.array(dtype=wp.float32)):
        i = wp.tid()
        dst[i] = src[i] + 1.0

    src = wp.array([1.0, 2.0, 4.0, 8.0], dtype=wp.float32, device="cuda:0")
    dst = wp.zeros(4, dtype=wp.float32, device="cuda:0")
    wp.launch(add_one, dim=4, inputs=[src], outputs=[dst], device="cuda:0")
    wp.synchronize_device("cuda:0")

    values = dst.numpy().tolist()
    result["kernel_output"] = values
    result["kernel_pass"] = values == [2.0, 3.0, 5.0, 9.0]
except Exception as exc:  # pragma: no cover - exercised in the Kit runtime
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()

print("RADEON_ZLUDA_WARP_PROBE=" + json.dumps(result, sort_keys=True))
omni.kit.app.get_app().post_uncancellable_quit(0 if result["kernel_pass"] else 7)
