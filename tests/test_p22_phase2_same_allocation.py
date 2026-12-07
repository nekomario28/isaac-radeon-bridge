import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


class P22Phase2SourceContractTest(unittest.TestCase):
    def test_native_overlay_reuses_canonical_p21(self):
        text = (ROOT / "tools/p22-p21-transport-overlay.cpp").read_text()
        self.assertIn('#include "p21-vulkan-retirement-final.cpp"', text)
        self.assertIn("retirement21(handle)", text)
        self.assertIn("p19State(handle)", text)
        self.assertIn("scheduleProducerReacquire", text)
        self.assertNotIn("struct RetirementState22", text)
        self.assertNotIn("struct P22Slot", text)
        self.assertNotIn("P22_MAX_RETIRE", text)

    def test_dual_export_is_transport_only(self):
        text = (ROOT / "tools/p22-vk-external-memory-wrap.cpp").read_text()
        self.assertIn("VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT", text)
        self.assertIn("VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT", text)
        self.assertIn("VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO", text)
        self.assertNotIn("vkCreateCommandPool", text)
        self.assertNotIn("slot_count", text)

    def test_exact_payload_parity_is_hard_requirement(self):
        native = (ROOT / "tools/p22-p21-transport-overlay.cpp").read_text()
        py = (ROOT / "experiments/sensory_lite/vulkan_scene_cache_p22.py").read_text()
        self.assertIn("opaque.points == dma.points", native)
        self.assertIn("opaque.meta == dma.meta", native)
        self.assertIn("P22 OPAQUE_FD vs DMA_BUF payload mismatch", native)
        self.assertIn("native.point_exact", py)
        self.assertIn("native.meta_exact", py)
        self.assertIn('"lifetime_authority": "P21"', py)

    def test_python_overlay_inherits_p21(self):
        text = (ROOT / "experiments/sensory_lite/vulkan_scene_cache_p22.py").read_text()
        self.assertIn("class VulkanSceneBackendP22(VulkanSceneBackendP21)", text)
        self.assertNotIn("def collect_retired", text)
        self.assertNotIn("def export_pointcloud_frame", text)
        self.assertNotIn("def submit_pointcloud_frame", text)


if __name__ == "__main__":
    unittest.main()
