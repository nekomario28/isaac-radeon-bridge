import importlib.util
from pathlib import Path
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "classify-p22-ros-lifecycle.py"
SPEC = importlib.util.spec_from_file_location("p22_ros_lifecycle_classifier", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class P22RosLifecycleClassifierTests(unittest.TestCase):
    def classify(self, text):
        return MODULE.classify_text(text)

    def test_graph_discovery_missing(self):
        out = self.classify(
            "P22_GRAPH_BOTH_VISIBLE=0\n"
            "P22_GRAPH_PUBLISHERS_MAX=0\n"
            "P22_GRAPH_SUBSCRIPTIONS_MAX=1\n"
            "P22_ENDPOINT_HEAP_PUBLISHER_MATCHED=0\n"
        )
        self.assertEqual(out["first_failure"], "GRAPH_DISCOVERY_MISSING")
        self.assertIs(out["lifecycle"]["graph_peer_visible"], False)
        self.assertEqual(out["graph"]["subscriptions_max"], 1)

    def test_graph_visible_but_dds_unmatched(self):
        out = self.classify(
            "P22_ENDPOINT_GRAPH_BOTH_VISIBLE=1\n"
            "P22_ENDPOINT_GRAPH_PUBLISHERS_MAX=1\n"
            "P22_ENDPOINT_GRAPH_SUBSCRIPTIONS_MAX=1\n"
            "P22_ENDPOINT_HEAP_PUBLISHER_MATCHED=0\n"
        )
        self.assertEqual(out["first_failure"], "GRAPH_VISIBLE_DDS_UNMATCHED")
        self.assertIs(out["lifecycle"]["reader_matched"], False)

    def test_invalid_equal_type_hashes_do_not_count_as_compatible(self):
        out = self.classify(
            "P22_ENDPOINT_GRAPH_BOTH_VISIBLE=1\n"
            "P22_GRAPH_TYPE_HASH_EQUAL=1\n"
            "P22_GRAPH_TYPE_HASH_BOTH_VALID=0\n"
            "P22_GRAPH_BUFBE_880_REGRESSION_SUSPECT=1\n"
            "P22_ENDPOINT_HEAP_PUBLISHER_MATCHED=0\n"
        )
        self.assertEqual(out["first_failure"], "GRAPH_TYPE_HASH_INVALID")
        self.assertEqual(out["endpoint_diagnosis"], "GRAPH_TYPE_HASH_INVALID")
        self.assertIn("RMW_FASTRTPS_880_BUFBE_TYPE_HASH", out["known_regressions"])
        self.assertEqual(out["cleared_regressions"], [])
        self.assertIs(out["graph"]["type_hash_equal"], True)
        self.assertIs(out["graph"]["type_hash_both_valid"], False)

    def test_post_880_invalid_hash_clears_missing_fix_hypothesis(self):
        out = self.classify(
            "ros-rolling-rmw-fastrtps-cpp=9.5.2-1resolute.20260811.210112\n"
            "P22_ENDPOINT_GRAPH_BOTH_VISIBLE=1\n"
            "P22_GRAPH_TYPE_HASH_EQUAL=1\n"
            "P22_GRAPH_TYPE_HASH_BOTH_VALID=0\n"
            "P22_GRAPH_BUFBE_880_REGRESSION_SUSPECT=1\n"
            "P22_ENDPOINT_HEAP_PUBLISHER_MATCHED=0\n"
        )
        self.assertEqual(out["first_failure"], "GRAPH_TYPE_HASH_INVALID")
        self.assertEqual(out["endpoint_diagnosis"], "POST_880_OR_LOCAL_TYPE_HASH_INVALID")
        self.assertEqual(out["known_regressions"], [])
        self.assertIn("RMW_FASTRTPS_880_BUFBE_TYPE_HASH", out["cleared_regressions"])
        self.assertEqual(out["provenance"]["rmw_fastrtps_cpp_version"], "9.5.2")
        self.assertIs(out["provenance"]["post_880_release"], True)

    def test_explicit_post_880_receipt_clears_missing_fix_hypothesis(self):
        out = self.classify(
            "P22_RMW_FASTRTPS_880_RELEASE_CLASS=POST_880_RELEASE\n"
            "P22_RMW_FASTRTPS_UPSTREAM_VERSION=9.5.2\n"
            "P22_GRAPH_TYPE_HASH_BOTH_VALID=0\n"
        )
        self.assertEqual(out["first_failure"], "GRAPH_TYPE_HASH_INVALID")
        self.assertEqual(out["endpoint_diagnosis"], "POST_880_OR_LOCAL_TYPE_HASH_INVALID")
        self.assertEqual(out["known_regressions"], [])
        self.assertIn("RMW_FASTRTPS_880_BUFBE_TYPE_HASH", out["cleared_regressions"])

    def test_below_950_version_does_not_prove_pre_880(self):
        out = self.classify(
            "ros-rolling-rmw-fastrtps-cpp=9.4.1-1resolute.20260401.000000\n"
            "P22_GRAPH_TYPE_HASH_BOTH_VALID=0\n"
        )
        self.assertEqual(out["provenance"]["rmw_fastrtps_cpp_version"], "9.4.1")
        self.assertIsNone(out["provenance"]["post_880_release"])
        self.assertIn("RMW_FASTRTPS_880_BUFBE_TYPE_HASH", out["known_regressions"])
        self.assertEqual(out["cleared_regressions"], [])

    def test_debian_epoch_is_accepted_in_package_version(self):
        out = self.classify(
            "ros-rolling-rmw-fastrtps-cpp=2:9.5.2-1resolute.20260811.210112\n"
            "P22_GRAPH_TYPE_HASH_BOTH_VALID=1\n"
        )
        self.assertEqual(out["provenance"]["rmw_fastrtps_cpp_version"], "9.5.2")
        self.assertIs(out["provenance"]["post_880_release"], True)

    def test_graph_type_incompatibility_precedes_dds_unmatched(self):
        out = self.classify(
            "P22_ENDPOINT_GRAPH_BOTH_VISIBLE=1\n"
            "P22_ENDPOINT_GRAPH_TOPIC_TYPE_EQUAL=0\n"
            "P22_ENDPOINT_HEAP_PUBLISHER_MATCHED=0\n"
        )
        self.assertEqual(out["first_failure"], "GRAPH_TYPE_INCOMPATIBLE")

    def test_graph_qos_incompatibility_precedes_dds_unmatched(self):
        out = self.classify(
            "P22_ENDPOINT_GRAPH_BOTH_VISIBLE=1\n"
            "P22_ENDPOINT_GRAPH_TOPIC_TYPE_EQUAL=1\n"
            "P22_ENDPOINT_GRAPH_TYPE_HASH_EQUAL=1\n"
            "P22_ENDPOINT_GRAPH_QOS_COMPATIBILITY=ERROR\n"
            "P22_ENDPOINT_GRAPH_QOS_COMPATIBILITY_REASON=reliability mismatch\n"
            "P22_ENDPOINT_HEAP_PUBLISHER_MATCHED=0\n"
        )
        self.assertEqual(out["first_failure"], "GRAPH_QOS_INCOMPATIBLE")
        self.assertEqual(out["graph"]["qos_compatibility"], "ERROR")
        self.assertEqual(out["graph"]["qos_reason"], "reliability mismatch")

    def test_exact_backend_filter_refines_reader_match_failure(self):
        out = self.classify(
            "P22_ENDPOINT_GRAPH_BOTH_VISIBLE=1\n"
            "P22_ENDPOINT_GRAPH_TOPIC_TYPE_EQUAL=1\n"
            "P22_ENDPOINT_GRAPH_TYPE_HASH_EQUAL=1\n"
            "P22_ENDPOINT_GRAPH_QOS_COMPATIBILITY=OK\n"
            "P22_ENDPOINT_HEAP_PUBLISHER_MATCHED=0\n"
            "P22_ENDPOINT_ANY_FILTER_BASE_MATCH=1\n"
            "P22_ENDPOINT_EXACT_FILTER_BASE_MATCH=0\n"
            "P22_ENDPOINT_FILTER_CLASS=EXACT_BACKEND_FILTER_SPECIFIC_DDS_UNMATCHED\n"
        )
        self.assertEqual(out["first_failure"], "GRAPH_VISIBLE_DDS_UNMATCHED")
        self.assertEqual(
            out["endpoint_diagnosis"],
            "EXACT_BACKEND_FILTER_SPECIFIC_DDS_UNMATCHED",
        )
        self.assertIs(out["filters"]["any_base_match"], True)
        self.assertIs(out["filters"]["exact_base_match"], False)

    def test_accelerated_filter_refines_reader_match_failure(self):
        out = self.classify(
            "P22_ENDPOINT_GRAPH_BOTH_VISIBLE=1\n"
            "P22_ENDPOINT_GRAPH_QOS_COMPATIBILITY=OK\n"
            "P22_ENDPOINT_HEAP_PUBLISHER_MATCHED=0\n"
            "P22_ENDPOINT_ANY_FILTER_BASE_MATCH=0\n"
            "P22_ENDPOINT_EXACT_FILTER_BASE_MATCH=0\n"
            "P22_ENDPOINT_FILTER_CLASS=ACCELERATED_BUFFER_AWARE_DDS_UNMATCHED\n"
        )
        self.assertEqual(out["first_failure"], "GRAPH_VISIBLE_DDS_UNMATCHED")
        self.assertEqual(
            out["endpoint_diagnosis"],
            "ACCELERATED_BUFFER_AWARE_DDS_UNMATCHED",
        )

    def test_impossible_filter_order_is_contradiction(self):
        out = self.classify(
            "P22_ENDPOINT_ANY_FILTER_BASE_MATCH=0\n"
            "P22_ENDPOINT_EXACT_FILTER_BASE_MATCH=1\n"
        )
        self.assertIn(
            "exact_filter_match=true while any_filter_match=false",
            out["contradictions"],
        )

    def test_canonical_descriptor_can_precede_reader_match(self):
        out = self.classify(
            "publisher_started=1\n"
            "subscriber_started=1\n"
            "publisher_reader_matched=0\n"
            "descriptor_ready=1\n"
            "write_enter=0\n"
            "write_return=0\n"
            "publish_sent=0\n"
            "broker_request=0\n"
            "broker_descriptor_sent=0\n"
            "broker_import=0\n"
        )
        self.assertEqual(out["first_failure"], "READER_MATCH_UNREACHED")
        self.assertEqual(out["contradictions"], [])
        self.assertIs(out["lifecycle"]["descriptor_ready"], True)

    def test_descriptor_ready_before_fastdds_write(self):
        out = self.classify(
            "P22_ROS_PUBLISH_MATCHED=1\n"
            "P22_VB_DESCRIPTOR=READY\n"
            "write_enter=0\n"
        )
        self.assertEqual(out["first_failure"], "BEFORE_FASTDDS_WRITE")

    def test_write_enter_without_return_is_stall(self):
        out = self.classify(
            "P22_ROS_PUBLISH_MATCHED=1\n"
            "P22_VB_DESCRIPTOR=READY\n"
            "P22_FASTDDS_WRITE=ENTER\n"
            "write_return=0\n"
        )
        self.assertEqual(out["first_failure"], "FASTDDS_WRITE_STALLED")

    def test_unknown_is_not_synthesized_false(self):
        out = self.classify("P22_ROS_SUB_READY=1\n")
        self.assertEqual(out["first_failure"], "UNKNOWN_INSUFFICIENT_EVIDENCE")
        self.assertIsNone(out["lifecycle"]["reader_matched"])
        self.assertIsNone(out["lifecycle"]["descriptor_ready"])

    def test_later_evidence_does_not_overwrite_earlier_failure(self):
        out = self.classify(
            "P22_ENDPOINT_GRAPH_BOTH_VISIBLE=0\n"
            "publisher_reader_matched=0\n"
            "P22_FASTDDS_WRITE=ENTER\n"
        )
        self.assertEqual(out["first_failure"], "GRAPH_DISCOVERY_MISSING")
        self.assertIn("write_enter=true while reader_matched=false", out["contradictions"])

    def test_closed_requires_entire_transport_closure(self):
        out = self.classify(
            "P22_ROS_PUBLISH_MATCHED=1\n"
            "P22_VB_DESCRIPTOR=READY\n"
            "P22_FASTDDS_WRITE=ENTER\n"
            "P22_FASTDDS_WRITE=RETURN\n"
            "P22_ROS_PUBLISH_SENT=1\n"
            "broker_request=1\n"
            "broker_descriptor_sent=1\n"
            "P22_ROS_SUB_BACKEND=vulkan-radeon\n"
            "P22_ROS_SUB_SUCCESSFUL_CONSUMES=1\n"
            "\"final_retirement_empty\": true\n"
        )
        self.assertEqual(out["first_failure"], "CLOSED")
        self.assertTrue(out["evidence_complete"])
        self.assertEqual(out["contradictions"], [])


if __name__ == "__main__":
    unittest.main()
