import unittest

from generate_tracker_module_surface import parse_macro_invocations, parse_regular_symbols


class TrackerModuleSurfaceTest(unittest.TestCase):
    def test_using_namespace_inside_method_keeps_members_private_to_class(self):
        source = """
namespace Python {
class VINetwork {
    void update() {
        using namespace track;
        auto values = std::vector<int>{};
    }
    void refresh_settings();
};
}
"""
        regular, _ = parse_regular_symbols("ml/VisualIdentification.h", "trex.ml", source)
        self.assertEqual([symbol.qualified for symbol in regular], ["Python::VINetwork"])

    def test_qualified_enum_preserves_following_alias(self):
        source = """
ENUM_CLASS(track::detect::,
           ObjectDetectionType, yolo)
namespace track::detect {
using ObjectDetectionType_t = ObjectDetectionType::Class;
}
"""
        macros, _ = parse_macro_invocations("core/default_config.h", "trex.core", source)
        regular, _ = parse_regular_symbols("core/default_config.h", "trex.core", source)
        self.assertEqual([symbol.qualified for symbol in macros], ["track::detect::ObjectDetectionType::Class"])
        self.assertIn("track::detect::ObjectDetectionType_t", {symbol.qualified for symbol in regular})


if __name__ == "__main__":
    unittest.main()
