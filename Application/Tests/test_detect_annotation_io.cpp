#include <gtest/gtest.h>
#include <tracking/AnnotationExporter.h>
#include <tracking/DetectAnnotationImporter.h>
#include <core/DetectionTypes.h>
#include <core/default_config.h>
#include <misc/GlobalSettings.h>
#include <thirdparty/fkYAML/node.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>

using namespace cmn;
using namespace track;
using namespace track::detect;
using namespace track::detect::annotation_export;
using namespace track::detect::annotation_import;

namespace {

Annotation make_annotation(uint8_t clid, AnnotationType type, std::vector<Annotation::Point_t> points) {
    return Annotation{
        .uid = 0,
        .clid = clid,
        .type = type,
        .points = std::move(points)
    };
}

AnnotationMap mixed_annotations() {
    AnnotationMap annotations;
    annotations[1_f].push_back(make_annotation(0, AnnotationType::BOX, {{10, 20, true}, {50, 80, true}}));
    annotations[3_f].push_back(make_annotation(1, AnnotationType::SEGMENTATION, {{0, 0, true}, {100, 0, true}, {100, 100, true}}));
    annotations[5_f].push_back(make_annotation(2, AnnotationType::POSE, {{25, 25, true}, {75, 75, true}}));
    return annotations;
}

file::Path make_temp_dataset(const std::string& name) {
    auto base = std::filesystem::temp_directory_path()
              / ("trex_annotation_importer_" + name + "_"
                 + Meta::toStr(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(base);
    return file::Path(base.string());
}

void write_file(const file::Path& path, const std::string& text = {}) {
    std::filesystem::create_directories(std::filesystem::path(path.str()).parent_path());
    std::ofstream out(path.str(), std::ios::binary);
    out << text;
}

ImportOptions default_import_options(const file::Path& dataset_file) {
    ImportOptions options;
    options.dataset_file = dataset_file;
    options.video_size = Size2(200, 100);
    options.converted_length = 50_f;
    options.source_start = 100_f;
    options.source_end = 150_f;
    return options;
}

}

TEST(DetectAnnotationExporter, ConvertsBoxToYolo) {
    auto annotation = make_annotation(2, AnnotationType::BOX, {{100, 50, true}, {300, 150, true}});
    
    EXPECT_EQ("2 0.5 0.5 0.5 0.5",
              annotation_to_yolo({}, annotation, Size2(400, 200), {}));
}

TEST(DetectAnnotationEditing, DraggingAboveTheFrameKeepsTheLastValidKeypoint) {
    auto annotation = make_annotation(0, AnnotationType::POSE, {{40, 12, false}});
    const Size2 frame_size(100, 50);

    EXPECT_FALSE(annotation.move_point(0, Vec2(40, -8), frame_size));
    EXPECT_EQ(annotation.points.front(), (Annotation::Point_t{40, 12, false}));

    EXPECT_TRUE(annotation.move_point(0, Vec2(40, 0), frame_size));
    EXPECT_EQ(annotation.points.front(), (Annotation::Point_t{40, 0, false}));
}

TEST(DetectAnnotationExporter, DistinguishesPixelLocationsFromGeometryBoundaries) {
    AnnotationMap annotations;
    annotations[0_f] = {make_annotation(0, AnnotationType::BOX, {{0, 0, true}, {100, 50, true}})};
    EXPECT_EQ("0 0.5 0.5 1 1", annotation_to_yolo({}, annotations.at(0_f).front(), Size2(100, 50), {}));
    EXPECT_NO_THROW(build_coco_json({}, annotations, {0_f}, Size2(100, 50), {}));

    for(auto type : {AnnotationType::POINT, AnnotationType::POSE}) {
        annotations[0_f] = {make_annotation(0, type, {{99, 49, true}})};
        EXPECT_NO_THROW(annotation_to_yolo({}, annotations.at(0_f).front(), Size2(100, 50), {"point"}, {}, 20.f));
        EXPECT_NO_THROW(build_coco_json({}, annotations, {0_f}, Size2(100, 50), {"point"}, {}, 20.f));
        for(auto point : {Annotation::Point_t{100, 49, true}, Annotation::Point_t{99, 50, true}}) {
            annotations[0_f].front().points = {point};
            EXPECT_THROW(annotation_to_yolo({}, annotations.at(0_f).front(), Size2(100, 50), {"point"}, {}, 20.f), std::exception);
            EXPECT_THROW(build_coco_json({}, annotations, {0_f}, Size2(100, 50), {"point"}, {}, 20.f), std::exception);
        }
    }
}

TEST(DetectAnnotationExporter, ConvertsSegmentationToYolo) {
    auto annotation = make_annotation(1, AnnotationType::SEGMENTATION, {{0, 0, true}, {400, 0, true}, {400, 200, true}});

    EXPECT_EQ("1 0 0 1 0 1 1",
              annotation_to_yolo({}, annotation, Size2(400, 200), {}));
}

TEST(DetectAnnotationExporter, ConvertsObbToYoloWithoutLosingCornerOrder) {
    auto annotation = make_annotation(2, static_cast<AnnotationType>(3), {{0, 50, true}, {50, 0, true}, {100, 50, true}, {50, 100, true}});

    EXPECT_EQ("2 0 0.25 0.125 0 0.25 0.25 0.125 0.5",
              annotation_to_yolo({}, annotation, Size2(400, 200), {}));
}

TEST(DetectAnnotationExporter, NormalizesEditedGeometryWithoutChangingAnnotations) {
    for(auto type : {AnnotationType::BOX, AnnotationType::OBB, AnnotationType::SEGMENTATION}) {
        const auto annotation = make_annotation(0, type, {{20, 20, true}, {70, 60, true}, {70, 20, true}, {20, 60, true}});
        const auto original = annotation.points;
        AnnotationMap annotations;
        annotations[0_f].push_back(annotation);
        const auto json = build_coco_json({}, annotations, {0_f}, Size2(100, 100), {});
        const auto& object = json.get_object().at("annotations").get_array().front().get_object();
        const auto& bbox = object.at("bbox").get_array();
        EXPECT_DOUBLE_EQ(20, bbox[0].get_number());
        EXPECT_DOUBLE_EQ(20, bbox[1].get_number());
        EXPECT_DOUBLE_EQ(50, bbox[2].get_number());
        EXPECT_DOUBLE_EQ(40, bbox[3].get_number());
        EXPECT_DOUBLE_EQ(2000, object.at("area").get_number());
        const auto yolo = annotation_to_yolo({}, annotation, Size2(100, 100), {});
        if(type == AnnotationType::BOX) {
            EXPECT_EQ("0 0.45 0.4 0.5 0.4", yolo);
        } else {
            const auto& polygon = object.at("segmentation").get_array().front().get_array();
            ASSERT_EQ(8u, polygon.size());
            std::set<std::pair<double, double>> corners;
            std::string expected = "0";
            for(size_t i = 0; i < polygon.size(); i += 2) {
                const auto x = polygon[i].get_number(), y = polygon[i + 1].get_number();
                corners.emplace(x, y);
                expected += " " + Meta::toStr(float(x) / 100.f) + " " + Meta::toStr(float(y) / 100.f);
            }
            EXPECT_EQ((std::set<std::pair<double, double>>{{20, 20}, {70, 20}, {70, 60}, {20, 60}}), corners);
            EXPECT_EQ(expected, yolo);
        }
        EXPECT_EQ(original, annotation.points);
        EXPECT_EQ(original, annotations.at(0_f).front().points);
        Options options;
        options.annotations = annotations;
        options.output_directory = file::Path("annotations");
        options.detect_format = type == AnnotationType::BOX ? ObjectDetectionFormat::boxes
            : type == AnnotationType::OBB ? ObjectDetectionFormat::obb : ObjectDetectionFormat::masks;
        EXPECT_TRUE(summarize(options, 1_f, Size2(100, 100)).can_export());
    }
}

TEST(DetectAnnotationExporter, PreservesConcaveSegmentationAndItsArea) {
    const auto annotation = make_annotation(0, AnnotationType::SEGMENTATION,
                                          {{0, 0, true}, {100, 0, true}, {100, 40, true}, {40, 40, true}, {40, 100, true}, {0, 100, true}});
    EXPECT_EQ("0 0 0 1 0 1 0.4 0.4 0.4 0.4 1 0 1",
              annotation_to_yolo({}, annotation, Size2(100, 100), {}));
    AnnotationMap annotations;
    annotations[0_f].push_back(annotation);
    const auto json = build_coco_json({}, annotations, {0_f}, Size2(100, 100), {});
    const auto& object = json.get_object().at("annotations").get_array().front().get_object();
    EXPECT_DOUBLE_EQ(6400, object.at("area").get_number());
    EXPECT_EQ(12u, object.at("segmentation").get_array().front().get_array().size());
}

TEST(DetectAnnotationExporter, FitsSkewedObbAtFloatPrecision) {
    const auto annotation = make_annotation(0, AnnotationType::OBB, {{30, 30, true}, {71, 50, true}, {60, 80, true}, {20, 60, true}});
    AnnotationMap annotations;
    annotations[0_f].push_back(annotation);
    const auto json = build_coco_json({}, annotations, {0_f}, Size2(100, 100), {});
    const auto& polygon = json.get_object().at("annotations").get_array().front()
        .get_object().at("segmentation").get_array().front().get_array();
    ASSERT_EQ(8u, polygon.size());
    std::vector<Vec2> corners;
    bool fractional = false;
    std::istringstream row(annotation_to_yolo({}, annotation, Size2(100, 100), {}));
    int clid;
    ASSERT_TRUE(bool(row >> clid));
    for(size_t i = 0; i < polygon.size(); i += 2) {
        const auto x = polygon[i].get_number(), y = polygon[i + 1].get_number();
        corners.emplace_back(x, y);
        fractional |= std::abs(x - std::round(x)) > 1e-4 || std::abs(y - std::round(y)) > 1e-4;
        double normalized_x, normalized_y;
        ASSERT_TRUE(bool(row >> normalized_x >> normalized_y));
        EXPECT_NEAR(x, normalized_x * 100, 1e-3);
        EXPECT_NEAR(y, normalized_y * 100, 1e-3);
    }
    EXPECT_TRUE(fractional);
    for(size_t i = 0; i < corners.size(); ++i) {
        const auto a = corners[(i + 1) % 4] - corners[i];
        const auto b = corners[(i + 2) % 4] - corners[(i + 1) % 4];
        EXPECT_NEAR(0, double(a.x) * b.x + double(a.y) * b.y, 0.01);
    }
}

TEST(DetectAnnotationExporter, RejectsObbFitOutsideImage) {
    const auto annotation = make_annotation(0, AnnotationType::OBB, {{0, 50, true}, {100, 0, true}, {200, 50, true}, {100, 100, true}});
    Options options;
    options.annotations[0_f].push_back(annotation);
    options.output_directory = file::Path("annotations");
    options.detect_format = ObjectDetectionFormat::obb;
    EXPECT_FALSE(summarize(options, 1_f, Size2(200, 100)).can_export());
    EXPECT_THROW(annotation_to_yolo({}, annotation, Size2(200, 100), {}), std::exception);
    EXPECT_THROW(build_coco_json({}, options.annotations, {0_f}, Size2(200, 100), {}), std::exception);
}

TEST(DetectAnnotationExporter, RejectsCollapsedGeometryInPreflightAndSerializers) {
    for(auto type : {AnnotationType::BOX, AnnotationType::OBB, AnnotationType::SEGMENTATION}) {
        const auto annotation = make_annotation(0, type, {{10, 10, true}, {10, 20, true}, {10, 30, true}, {10, 40, true}});
        Options options;
        options.annotations[0_f].push_back(annotation);
        options.output_directory = file::Path("annotations");
        options.detect_format = type == AnnotationType::BOX ? ObjectDetectionFormat::boxes
            : type == AnnotationType::OBB ? ObjectDetectionFormat::obb : ObjectDetectionFormat::masks;
        EXPECT_FALSE(summarize(options, 1_f, Size2(100, 100)).can_export());
        EXPECT_THROW(annotation_to_yolo({}, annotation, Size2(100, 100), {}), std::exception);
        EXPECT_THROW(build_coco_json({}, options.annotations, {0_f}, Size2(100, 100), {}), std::exception);
    }
}

TEST(DetectAnnotationImporter, ImportsPoloPointAtOrigin) {
    auto root = make_temp_dataset("polo_origin");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "frame_000110.jpg");
    write_file(root / "labels" / "frame_000110.txt", "0 12.5 0 0\n");

    auto preview = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors) << Meta::toStr(preview.warnings);
    const auto& annotation = preview.annotations.at(10_f).front();
    EXPECT_EQ(static_cast<AnnotationType>(4), annotation.type);
    ASSERT_EQ(1u, annotation.points.size());
    EXPECT_EQ(Annotation::Point_t(0, 0, true), annotation.points.front());
    EXPECT_EQ(task_t::points, preview.task);
    EXPECT_EQ(ObjectDetectionFormat::points, preview.metadata.imported_detect_format);
    EXPECT_FLOAT_EQ(12.5f, preview.metadata.imported_point_radii.at(0));
    EXPECT_TRUE(preview.metadata.point_radii_changed);
}

TEST(DetectAnnotationDataset, PreservesTypeIdsAndNewTypesInSettings) {
    EXPECT_EQ(0, int(AnnotationType::BOX));
    EXPECT_EQ(1, int(AnnotationType::POSE));
    EXPECT_EQ(2, int(AnnotationType::SEGMENTATION));
    EXPECT_EQ(3, int(AnnotationType::OBB));
    EXPECT_EQ(4, int(AnnotationType::POINT));
    EXPECT_EQ(5, int(AnnotationType::EMPTY));
    AnnotationMap annotations;
    annotations[0_f] = {
        make_annotation(0, AnnotationType::OBB, {{0, 0, true}, {20, 0, true}, {20, 10, true}, {0, 10, true}}),
        make_annotation(1, AnnotationType::POINT, {{0, 0, true}})
    };
    annotations[1_f] = {make_annotation(0, AnnotationType::EMPTY, {})};
    auto restored = AnnotationMap::fromStr(annotations.toStr());
    ASSERT_EQ(2u, restored.at(0_f).size());
    EXPECT_EQ(AnnotationType::OBB, restored.at(0_f)[0].type);
    EXPECT_EQ(AnnotationType::POINT, restored.at(0_f)[1].type);
    EXPECT_EQ(annotations.at(0_f)[1].points, restored.at(0_f)[1].points);
    EXPECT_EQ(1u, restored.at(0_f)[1].uid);
    EXPECT_EQ(AnnotationType::EMPTY, restored.at(1_f).front().type);
    EXPECT_TRUE(restored.at(1_f).front().points.empty());
    const auto counts = count_annotation_types(restored);
    EXPECT_EQ(1u, counts.obbs);
    EXPECT_EQ(1u, counts.points);
    EXPECT_EQ(1u, counts.empties);
    EXPECT_EQ(3u, counts.total());

    annotations.sources()["input.mp4"] = restored;
    auto nested = AnnotationMap::fromStr(annotations.toStr());
    EXPECT_EQ(AnnotationType::POINT, nested.sources().at("input.mp4").at(0_f)[1].type);
    EXPECT_EQ(AnnotationType::EMPTY, nested.sources().at("input.mp4").at(1_f).front().type);
}

TEST(DetectAnnotationDataset, PreservesEmptyFrameInJsonAndTypeFilters) {
    AnnotationMap annotations = mixed_annotations();
    annotations[2_f] = {make_annotation(0, AnnotationType::EMPTY, {})};
    const auto json = annotations.at(2_f).front().to_json();
    ASSERT_TRUE(json.is_array());
    ASSERT_EQ(3u, json.get_array().size());
    EXPECT_EQ(0, json.get_array()[0].get_number());
    EXPECT_EQ(5, json.get_array()[1].get_number());
    EXPECT_TRUE(json.get_array()[2].get_array().empty());
    const auto restored = AnnotationMap::fromStr(glz::write_json(annotations.to_json()).value());
    EXPECT_EQ(AnnotationType::EMPTY, restored.at(2_f).front().type);
    EXPECT_EQ(annotations.at(1_f), restored.at(1_f));

    auto filtered = filter_annotation_types(annotations, false, false, false);
    ASSERT_EQ(1u, filtered.size());
    EXPECT_EQ(annotations.at(2_f), filtered.at(2_f));
    for(auto format : {ObjectDetectionFormat::boxes, ObjectDetectionFormat::masks,
                      ObjectDetectionFormat::poses, ObjectDetectionFormat::obb, ObjectDetectionFormat::points})
    {
        Options options;
        options.annotations = annotations;
        options.detect_format = format;
        EXPECT_EQ(annotations.at(2_f), select_annotations(options).at(2_f));
    }
    const auto backgrounds = sample_background_frames(annotations, 6_f, 6, 1337);
    EXPECT_EQ((std::vector<Frame_t>{0_f, 4_f}), backgrounds);
}

TEST(DetectAnnotationDataset, ObjectAnnotationsReplaceFrameWideEmptyMarkers) {
    AnnotationMap annotations;
    const auto empty = make_annotation(0, AnnotationType::EMPTY, {});
    const auto box = make_annotation(1, AnnotationType::BOX, {{10, 10, true}, {20, 20, true}});
    annotations[0_f] = {empty, box, empty};
    annotations[1_f] = {empty, empty};
    const auto restored = AnnotationMap::fromStr(annotations.toStr());
    ASSERT_EQ(1u, restored.at(0_f).size());
    EXPECT_EQ(box, restored.at(0_f).front());
    EXPECT_EQ((std::vector<Annotation>{empty}), restored.at(1_f));
    const auto counts = count_annotation_types(annotations);
    EXPECT_EQ(1u, counts.boxes);
    EXPECT_EQ(1u, counts.empties);
    EXPECT_EQ(2u, counts.total());
    const auto filtered = filter_annotation_types(annotations, false, true, false);
    EXPECT_FALSE(filtered.contains(0_f));
    EXPECT_EQ((std::vector<Annotation>{empty}), filtered.at(1_f));
    annotations.sources()["input.mp4"] = annotations;
    const auto nested = AnnotationMap::fromStr(annotations.toStr());
    EXPECT_EQ((std::vector<Annotation>{box}), nested.sources().at("input.mp4").at(0_f));
}

TEST(DetectAnnotationExporter, EmptyFrameHasNoObjectGeometryOrCategory) {
    GlobalSettings::write([](Configuration& config) { ::default_config::get(config); });
    (void)track::detect::yolo::names::get_map();
    SETTING(detect_classes) = cmn::blob::MaybeObjectClass_t{};
    auto empty = make_annotation(255, AnnotationType::EMPTY, {});
    EXPECT_EQ("", annotation_to_yolo({}, empty, Size2(100, 100), {}));
    AnnotationMap annotations;
    annotations[1_f] = {empty};
    const auto json = build_coco_json({}, annotations, {1_f}, Size2(100, 100), {});
    EXPECT_EQ(1u, json.get_object().at("images").get_array().size());
    EXPECT_TRUE(json.get_object().at("annotations").get_array().empty());
    EXPECT_TRUE(json.get_object().at("categories").get_array().empty());
    annotations[1_f].push_back(make_annotation(2, AnnotationType::BOX, {{10, 10, true}, {20, 20, true}}));
    const auto mixed = build_coco_json({}, annotations, {1_f}, Size2(100, 100), {});
    ASSERT_EQ(1u, mixed.get_object().at("annotations").get_array().size());
    EXPECT_EQ(2, mixed.get_object().at("annotations").get_array().front().get_object().at("category_id").get_number());
    EXPECT_EQ(1u, mixed.get_object().at("categories").get_array().size());
    annotations[1_f] = {empty};

    Options options;
    options.annotations = annotations;
    options.detect_format = ObjectDetectionFormat::boxes;
    options.output_directory = file::Path("annotations");
    auto summary = summarize(options, 2_f, Size2(100, 100));
    EXPECT_TRUE(summary.can_export()) << Meta::toStr(summary.errors);
    EXPECT_EQ(1u, summary.annotated_frames);
    EXPECT_EQ(1u, summary.total_images);
    EXPECT_EQ(1u, summary.counts.empties);

    empty.points = {{10, 10, true}};
    EXPECT_THROW(annotation_to_yolo({}, empty, Size2(100, 100), {}), std::exception);
    annotations[1_f] = {empty};
    EXPECT_THROW(build_coco_json({}, annotations, {1_f}, Size2(100, 100), {}), std::exception);
    options.annotations = annotations;
    EXPECT_FALSE(summarize(options, 2_f, Size2(100, 100)).can_export());
}

TEST(DetectAnnotationExporter, EmptyFramesDoNotChangePointCategoryMetadata) {
    GlobalSettings::write([](Configuration& config) { ::default_config::get(config); });
    (void)track::detect::yolo::names::get_map();
    SETTING(detect_classes) = cmn::blob::MaybeObjectClass_t(blob::ObjectClass_t{{0, "fish"}, {1, "other"}});
    AnnotationMap annotations;
    annotations[0_f] = {make_annotation(0, AnnotationType::POINT, {{10, 10, true}})};
    annotations[1_f] = {make_annotation(255, AnnotationType::EMPTY, {})};
    const auto json = build_coco_json({}, annotations, {0_f, 1_f}, Size2(100, 100), {}, {}, 20.f);
    const auto& categories = json.get_object().at("categories").get_array();
    EXPECT_EQ(2u, categories.size());
    for(const auto& category : categories) {
        EXPECT_EQ("point", category.get_object().at("trex_annotation_type").get_string());
        EXPECT_EQ(20, category.get_object().at("trex_point_radius").get_number());
    }
    SETTING(detect_classes) = cmn::blob::MaybeObjectClass_t{};
}

TEST(DetectAnnotationExporter, UsesClassRadiusBeforeImageSizeFallback) {
    auto point = make_annotation(2, AnnotationType::POINT, {{100, 50, true}});
    const Size2 individual_image_size(80, 120);
    const float fallback = 0.5f * std::max(individual_image_size.width, individual_image_size.height);
    EXPECT_EQ("2 60 0.25 0.25", annotation_to_yolo({}, point, Size2(400, 200), {}, {}, fallback));
    EXPECT_EQ("2 7.5 0.25 0.25", annotation_to_yolo({}, point, Size2(400, 200), {}, {{2, 7.5f}}, fallback));
    EXPECT_THROW(annotation_to_yolo({}, point, Size2(400, 200), {}, {{2, 0.f}}, fallback), std::exception);
    EXPECT_THROW(annotation_to_yolo({}, point, Size2(400, 200), {}, {}, 0.f), std::exception);
    EXPECT_THROW(annotation_to_yolo({}, point, Size2(400, 200), {}, {}, std::numeric_limits<float>::infinity()), std::exception);
}

TEST(DetectAnnotationExporter, RejectsMalformedObbAndPointGeometry) {
    for(auto type : {AnnotationType::OBB, AnnotationType::POINT}) {
        auto annotation = make_annotation(0, type, {{10, 10, true}, {20, 20, true}});
        EXPECT_THROW(annotation_to_yolo({}, annotation, Size2(100, 100), {}, {}, 20.f), std::exception);
    }
    auto outside = make_annotation(0, AnnotationType::POINT, {{101, 0, true}});
    EXPECT_THROW(annotation_to_yolo({}, outside, Size2(100, 100), {}, {}, 20.f), std::exception);
}

TEST(DetectAnnotationExporter, SelectsOnlyDetectFormatForBothDatasets) {
    Options options;
    options.annotations = mixed_annotations();
    options.annotations[6_f].push_back(make_annotation(3, AnnotationType::OBB, {{0, 0, true}, {20, 0, true}, {20, 10, true}, {0, 10, true}}));
    options.annotations[7_f].push_back(make_annotation(4, AnnotationType::POINT, {{0, 0, true}}));
    options.output_directory = file::Path("annotations");
    options.keypoint_names = {"nose", "tail"};
    options.fallback_point_radius = 60.f;
    const std::vector<std::pair<ObjectDetectionFormat_t, AnnotationType>> types{
        {ObjectDetectionFormat::boxes, AnnotationType::BOX},
        {ObjectDetectionFormat::masks, AnnotationType::SEGMENTATION},
        {ObjectDetectionFormat::poses, AnnotationType::POSE},
        {ObjectDetectionFormat::obb, AnnotationType::OBB},
        {ObjectDetectionFormat::points, AnnotationType::POINT}
    };
    for(auto format : {annotation_dataset::format_t::yolo, annotation_dataset::format_t::coco}) {
        options.format = format;
        for(auto [detect_format, type] : types) {
            options.detect_format = detect_format;
            auto selected = select_annotations(options);
            ASSERT_EQ(1u, selected.size());
            EXPECT_EQ(type, selected.begin()->second.front().type);
            auto summary = summarize(options, 10_f, Size2(100, 100));
            EXPECT_TRUE(summary.can_export()) << Meta::toStr(summary.errors);
            EXPECT_EQ(1u, summary.counts.total());
            EXPECT_EQ(1u, summary.annotated_frames);
            EXPECT_EQ(type == AnnotationType::POSE ? 2u : 0u, summary.keypoint_names.size());
        }
        options.detect_format = ObjectDetectionFormat::none;
        EXPECT_FALSE(summarize(options, 10_f, Size2(100, 100)).can_export());
    }
    options.detect_format = ObjectDetectionFormat::points;
    options.annotations.erase(7_f);
    EXPECT_FALSE(summarize(options, 10_f, Size2(100, 100)).can_export());
}

TEST(DetectAnnotationImporter, DistinguishesObbFromPolygonUsingTaskMetadataOrOverride) {
    auto root = make_temp_dataset("obb_task");
    write_file(root / "images" / "frame_000110.jpg");
    write_file(root / "labels" / "frame_000110.txt", "0 0 0 1 0 1 1 0 1\n");
    auto options = default_import_options(root / "data.yaml");
    for(const auto& task : {std::string{}, std::string("task: obb\n"), std::string("task: segment\n")}) {
        write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n" + task);
        options.task = task_t::unknown;
        auto automatic = preview_yolo_import(options, import_scope_t::all_videos);
        ASSERT_TRUE(automatic.can_import()) << Meta::toStr(automatic.errors);
        EXPECT_EQ(task == "task: obb\n" ? AnnotationType::OBB : AnnotationType::SEGMENTATION,
                  automatic.annotations.at(10_f).front().type);
        options.task = task_t::obb;
        auto obb = preview_yolo_import(options, import_scope_t::all_videos);
        ASSERT_TRUE(obb.can_import());
        EXPECT_EQ(AnnotationType::OBB, obb.annotations.at(10_f).front().type);
        EXPECT_EQ(ObjectDetectionFormat::obb, obb.metadata.imported_detect_format);
        EXPECT_EQ(Annotation::Point_t(0, 0, true), obb.annotations.at(10_f).front().points.front());
        options.task = task_t::segmentation;
        auto polygon = preview_yolo_import(options, import_scope_t::all_videos);
        ASSERT_TRUE(polygon.can_import());
        EXPECT_EQ(AnnotationType::SEGMENTATION, polygon.annotations.at(10_f).front().type);
    }
}

TEST(DetectAnnotationImporter, RejectsMalformedNewLabelTypesAtomically) {
    auto root = make_temp_dataset("new_invalid_rows");
    write_file(root / "images" / "frame_000110.jpg");
    auto options = default_import_options(root / "data.yaml");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\ntask: locate\n");
    struct Case {
        const char* description;
        std::string row;
    };
    const Case invalid_points[] {
        {"Conflicting radii for the same class", "0 5 0 0\n0 6 0.5 0.5\n"},
        {"Negative radius", "0 -1 0.5 0.5\n"},
        {"Normalized x coordinate outside the image", "0 5 1.1 0\n"},
        {"Non-finite radius", "0 nan 0 0\n"},
        {"Missing y coordinate", "0 5 0.5\n"}
    };
    for(const auto& [description, row] : invalid_points) {
        SCOPED_TRACE(description);
        write_file(root / "labels" / "frame_000110.txt", row);
        auto preview = preview_yolo_import(options, import_scope_t::all_videos);
        EXPECT_FALSE(preview.can_import());
        EXPECT_TRUE(preview.annotations.empty());
        EXPECT_TRUE(preview.source_annotations.empty());
        EXPECT_TRUE(preview.metadata.imported_point_radii.empty());
        EXPECT_FALSE(preview.warnings.empty());
    }

    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\ntask: obb\n");
    const Case invalid_boxes[] {
        {"Missing fourth corner", "0 0 0 1 0 1 1\n"},
        {"Corner outside the normalized image", "0 -0.1 0 1 0 1 1 0 1\n"},
        {"Non-finite corner coordinate", "0 nan 0 1 0 1 1 0 1\n"}
    };
    for(const auto& [description, row] : invalid_boxes) {
        SCOPED_TRACE(description);
        write_file(root / "labels" / "frame_000110.txt", row);
        EXPECT_FALSE(preview_yolo_import(options, import_scope_t::all_videos).can_import());
    }
}

TEST(DetectAnnotationImporter, ValidatesPoloRadiusMetadataAgainstRows) {
    auto root = make_temp_dataset("polo_radii");
    write_file(root / "images" / "frame_000110.jpg");
    write_file(root / "labels" / "frame_000110.txt", "0 5 0 0\n");
    auto options = default_import_options(root / "data.yaml");
    options.current_point_radii = {{0, 5.f}, {7, 23.f}};
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\ntask: locate\nradii: {0: 5}\n");
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);
    ASSERT_TRUE(preview.can_import());
    EXPECT_FALSE(preview.metadata.point_radii_changed);
    EXPECT_EQ(1u, preview.metadata.imported_point_radii.size());
    EXPECT_FLOAT_EQ(23.f, options.current_point_radii.at(7));
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\ntask: locate\nradii: {0: 6}\n");
    EXPECT_FALSE(preview_yolo_import(options, import_scope_t::all_videos).can_import());
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\nradii: {0: -1}\n");
    EXPECT_FALSE(preview_yolo_import(options, import_scope_t::all_videos).can_import());

    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\ntask: locate\nradii: {0: 0.0000001}\n");
    write_file(root / "labels" / "frame_000110.txt",
               annotation_to_yolo({}, make_annotation(0, AnnotationType::POINT, {{0, 0, true}}), Size2(200, 100), {}, {{0, 1e-7f}}) + "\n");
    EXPECT_TRUE(preview_yolo_import(options, import_scope_t::all_videos).can_import());
}

TEST(DetectAnnotationExporter, StoresCocoObbAreaAndVisibleOriginPoint) {
    AnnotationMap annotations;
    annotations[0_f].push_back(make_annotation(0, AnnotationType::OBB, {{0, 50, true}, {50, 0, true}, {100, 50, true}, {50, 100, true}}));
    auto obb_json = build_coco_json({}, annotations, {0_f}, Size2(200, 100), {});
    const auto& obb = obb_json.get_object().at("annotations").get_array().front().get_object();
    ASSERT_TRUE(obb.at("trex_annotation_type").is_string());
    EXPECT_EQ("obb", obb.at("trex_annotation_type").get_string());
    EXPECT_DOUBLE_EQ(5000, obb.at("area").get_number());
    EXPECT_DOUBLE_EQ(100, obb.at("bbox").get_array()[2].get_number());
    EXPECT_DOUBLE_EQ(100, obb.at("bbox").get_array()[3].get_number());

    annotations[0_f] = {make_annotation(0, AnnotationType::POINT, {{0, 0, true}})};
    auto point_json = build_coco_json({}, annotations, {0_f}, Size2(200, 100), {}, {}, 60.f);
    const auto& point = point_json.get_object().at("annotations").get_array().front().get_object();
    ASSERT_TRUE(point.at("trex_annotation_type").is_string());
    EXPECT_EQ("point", point.at("trex_annotation_type").get_string());
    const auto& category = point_json.get_object().at("categories").get_array().front().get_object();
    ASSERT_TRUE(category.at("trex_annotation_type").is_string());
    EXPECT_EQ("point", category.at("trex_annotation_type").get_string());
    EXPECT_DOUBLE_EQ(0, point.at("area").get_number());
    EXPECT_DOUBLE_EQ(1, point.at("num_keypoints").get_number());
    const auto& keypoint = point.at("keypoints").get_array();
    ASSERT_EQ(3u, keypoint.size());
    EXPECT_DOUBLE_EQ(0, keypoint[0].get_number());
    EXPECT_DOUBLE_EQ(0, keypoint[1].get_number());
    EXPECT_DOUBLE_EQ(2, keypoint[2].get_number());
    for(const auto& value : point.at("bbox").get_array())
        EXPECT_DOUBLE_EQ(0, value.get_number());
}

TEST(DetectAnnotationImporter, DoesNotInferNewCocoTypesWithoutMarkers) {
    auto root = make_temp_dataset("coco_type_markers");
    const auto dataset = root / "_annotations.coco.json";
    const std::string prefix = R"({"images":[{"id":1,"file_name":"frame_000110.jpg","width":200,"height":100}],"categories":[{"id":0,"name":"fish"}],"annotations":[{"id":1,"image_id":1,"category_id":0,)";
    auto options = default_import_options(dataset);
    options.format = annotation_dataset::format_t::coco;
    write_file(dataset, prefix + R"("segmentation":[[0,0,100,0,100,100,0,100]]}]})");
    auto polygon = preview_coco_import(options);
    ASSERT_TRUE(polygon.can_import());
    EXPECT_EQ(AnnotationType::SEGMENTATION, polygon.annotations.at(10_f).front().type);
    write_file(dataset, prefix + R"("keypoints":[20,30,2]}]})");
    auto pose = preview_coco_import(options);
    ASSERT_TRUE(pose.can_import());
    EXPECT_EQ(AnnotationType::POSE, pose.annotations.at(10_f).front().type);
    for(const std::string geometry : {
        R"("trex_annotation_type":"obb","segmentation":[[0,0,100,0,100,100]])",
        R"("trex_annotation_type":"obb","segmentation":[[0,0,100,0,100,100,0,100],[0,0,10,0,10,10,0,10]])",
        R"("trex_annotation_type":"point","keypoints":[0,0,0])",
        R"("trex_annotation_type":"point","keypoints":[0,0,2,10,10,2])",
        R"("trex_annotation_type":"point","keypoints":[201,0,2])"
    }) {
        write_file(dataset, prefix + geometry + "}]}");
        auto invalid = preview_coco_import(options);
        EXPECT_FALSE(invalid.can_import());
        EXPECT_FALSE(invalid.errors.empty());
    }
}

TEST(DetectAnnotationExporter, RoundTripsObbAndPointDatasetsAndExcludesOtherTypesFromBackgrounds) {
    GlobalSettings::write([](Configuration& config) { ::default_config::get(config); });
    (void)track::detect::yolo::names::get_map();
    SETTING(detect_classes) = cmn::blob::MaybeObjectClass_t{};
    auto root = make_temp_dataset("new_dataset_roundtrip");
    std::vector<file::Path> source_paths;
    for(size_t i = 0; i < 3; ++i) {
        auto path = root / ("input_" + Meta::toStr(i) + ".png");
        ASSERT_TRUE(cv::imwrite(path.str(), cv::Mat(100, 200, CV_8UC3, cv::Scalar(0, 0, 0))));
        source_paths.push_back(path.str());
    }
    for(auto format : {annotation_dataset::format_t::yolo, annotation_dataset::format_t::coco}) {
        for(auto type : {AnnotationType::OBB, AnnotationType::POINT}) {
            Options options;
            options.format = format;
            options.detect_format = type == AnnotationType::OBB ? ObjectDetectionFormat::obb : ObjectDetectionFormat::points;
            options.source = file::PathArray::from_files(source_paths);
            options.source_start = 100_f;
            options.video_source_basename = "input.mp4";
            options.output_directory = root / (options.format.str() + "_" + options.detect_format.str());
            options.background_percent = 100.f;
            options.fallback_point_radius = 60.f;
            options.point_radii = {{0, 12.5f}};
            options.keypoint_names = {"unrelated_pose_keypoint"};
            const auto annotation = type == AnnotationType::OBB
                ? make_annotation(0, type, {{0, 50, true}, {50, 0, true}, {100, 50, true}, {50, 100, true}})
                : make_annotation(0, type, {{0, 0, true}});
            options.annotations[0_f].push_back(annotation);
            options.annotations[1_f].push_back(make_annotation(0, AnnotationType::BOX, {{10, 10, true}, {20, 20, true}}));

            auto summary = export_dataset(options);
            EXPECT_EQ(1u, summary.annotated_frames);
            EXPECT_EQ(1u, summary.background_frames);
            const auto mapping = (options.output_directory / "frame_mapping.csv").read_file();
            EXPECT_NE(std::string::npos, mapping.find(frame_stem(options.source, 0_f)));
            EXPECT_EQ(std::string::npos, mapping.find(frame_stem(options.source, 1_f)));
            EXPECT_NE(std::string::npos, mapping.find(frame_stem(options.source, 2_f)));

            auto dataset = options.output_directory / "data.yaml";
            if(format == annotation_dataset::format_t::coco)
                dataset = options.output_directory / "train" / "_annotations.coco.json";
            else {
                auto yaml = fkyaml::node::deserialize(dataset.read_file());
                EXPECT_EQ(type == AnnotationType::OBB ? "obb" : "locate", yaml["task"].get_value<std::string>());
                EXPECT_FALSE(yaml.contains("kpt_shape"));
                if(type == AnnotationType::POINT)
                    EXPECT_FLOAT_EQ(12.5f, yaml["radii"][0].get_value<float>());
            }
            auto import_options = default_import_options(dataset);
            import_options.format = format;
            import_options.current_source_basename = "input.mp4";
            import_options.frame_mapping_csv = options.output_directory / "frame_mapping.csv";
            auto preview = preview_dataset_import(import_options, import_scope_t::all_videos);
            ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors) << Meta::toStr(preview.warnings);
            ASSERT_EQ(2u, preview.annotations.size());
            ASSERT_EQ(1u, preview.annotations.at(0_f).size());
            EXPECT_EQ(annotation, preview.annotations.at(0_f).front());
            EXPECT_EQ(AnnotationType::EMPTY, preview.annotations.at(2_f).front().type);
            EXPECT_EQ(1u, preview.counts.empties);
            EXPECT_TRUE(preview.metadata.imported_keypoint_names.empty());
            EXPECT_FALSE(preview.metadata.imported_skeletons);
            if(type == AnnotationType::POINT)
                EXPECT_FLOAT_EQ(12.5f, preview.metadata.imported_point_radii.at(0));
            auto applied = apply_dataset_import(preview, {}, merge_mode_t::replace, import_scope_t::current_video);
            EXPECT_EQ(annotation, applied.at(0_f).front());
        }
    }
}

TEST(DetectAnnotationExporter, RoundTripsExplicitEmptyFramesForEveryDatasetTask) {
    GlobalSettings::write([](Configuration& config) { ::default_config::get(config); });
    (void)track::detect::yolo::names::get_map();
    SETTING(detect_classes) = cmn::blob::MaybeObjectClass_t{};
    const auto root = make_temp_dataset("empty_roundtrip");
    const auto source = root / "input.png";
    ASSERT_TRUE(cv::imwrite(source.str(), cv::Mat(100, 200, CV_8UC3, cv::Scalar(0, 0, 0))));
    for(auto format : {annotation_dataset::format_t::yolo, annotation_dataset::format_t::coco}) {
        for(auto task : {ObjectDetectionFormat::boxes, ObjectDetectionFormat::masks,
                         ObjectDetectionFormat::poses, ObjectDetectionFormat::obb, ObjectDetectionFormat::points})
        {
            Options options;
            options.format = format;
            options.detect_format = task;
            options.source = file::PathArray::from_files({source});
            options.source_start = 100_f;
            options.video_source_basename = "input.mp4";
            options.output_directory = root / (options.format.str() + "_" + options.detect_format.str());
            options.annotations[0_f] = {make_annotation(255, AnnotationType::EMPTY, {})};
            const auto summary = export_dataset(options);
            EXPECT_EQ(1u, summary.annotated_frames);
            EXPECT_EQ(0u, summary.background_frames);
            EXPECT_EQ(1u, summary.counts.empties);
            const auto stem = frame_stem(options.source, 0_f);
            auto dataset = options.output_directory / "data.yaml";
            if(format == annotation_dataset::format_t::yolo) {
                EXPECT_TRUE((options.output_directory / "train" / "images" / (stem + ".jpg")).exists());
                const auto label = options.output_directory / "train" / "labels" / (stem + ".txt");
                ASSERT_TRUE(label.exists());
                EXPECT_TRUE(label.read_file().empty());
                const auto yaml = fkyaml::node::deserialize(dataset.read_file());
                EXPECT_TRUE(yaml["names"].as_map().empty());
                EXPECT_EQ(0, yaml["nc"].get_value<int>());
            } else {
                dataset = options.output_directory / "train" / "_annotations.coco.json";
                EXPECT_TRUE((options.output_directory / "train" / (stem + ".jpg")).exists());
                glz::generic json;
                ASSERT_EQ(glz::error_code::none, glz::read_json(json, dataset.read_file()));
                EXPECT_EQ(1u, json.get_object().at("images").get_array().size());
                EXPECT_TRUE(json.get_object().at("annotations").get_array().empty());
                EXPECT_TRUE(json.get_object().at("categories").get_array().empty());
            }
            auto imported = default_import_options(dataset);
            imported.format = format;
            imported.current_source_basename = "input.mp4";
            imported.frame_mapping_csv = options.output_directory / "frame_mapping.csv";
            const auto preview = preview_dataset_import(imported, import_scope_t::all_videos);
            ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors) << Meta::toStr(preview.warnings);
            ASSERT_EQ(1u, preview.annotations.size());
            ASSERT_EQ(1u, preview.annotations.at(0_f).size());
            EXPECT_EQ(AnnotationType::EMPTY, preview.annotations.at(0_f).front().type);
            EXPECT_TRUE(preview.annotations.at(0_f).front().points.empty());
            EXPECT_EQ(AnnotationType::EMPTY, preview.source_annotations.at("input.mp4").at(100_f).front().type);
            EXPECT_TRUE(preview.metadata.imported_class_names.empty());
            if(format == annotation_dataset::format_t::yolo)
                EXPECT_EQ(task, preview.metadata.imported_detect_format);
            else
                EXPECT_FALSE(preview.metadata.detect_format_changed);
            const auto applied = apply_dataset_import(preview, {}, merge_mode_t::replace, import_scope_t::current_video);
            EXPECT_EQ(AnnotationType::EMPTY, applied.at(0_f).front().type);
        }
    }
}

TEST(DetectAnnotationImporter, ImportsOnlyExistingEmptyYoloLabelsAsEmptyFrames) {
    const auto root = make_temp_dataset("empty_labels");
    write_file(root / "data.yaml", "path: .\ntrain: images\ntask: detect\nnames: [fish]\n");
    for(int frame = 110; frame <= 112; ++frame)
        write_file(root / "images" / ("frame_000" + Meta::toStr(frame) + ".jpg"));
    write_file(root / "labels" / "frame_000110.txt", " \n\t\n");
    write_file(root / "labels" / "frame_000112.txt", "0 0.5 nope 0.5 0.5\n");
    const auto preview = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);
    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    ASSERT_EQ(1u, preview.annotations.size());
    EXPECT_EQ(AnnotationType::EMPTY, preview.annotations.at(10_f).front().type);
    EXPECT_EQ(1u, preview.counts.empties);
    EXPECT_EQ(task_t::boxes, preview.task);
}

TEST(DetectAnnotationImporter, ObjectAnnotationsWinOverEmptyFramesInBothMergeOrders) {
    const auto empty = make_annotation(0, AnnotationType::EMPTY, {});
    const auto box = make_annotation(1, AnnotationType::BOX, {{10, 10, true}, {20, 20, true}});
    for(bool incoming_empty : {false, true}) {
        ImportPreview preview;
        preview.annotations[0_f] = {incoming_empty ? empty : box};
        preview.source_annotations["input.mp4"][100_f] = preview.annotations.at(0_f);
        AnnotationMap existing;
        existing[0_f] = {incoming_empty ? box : empty};
        existing.sources()["input.mp4"][100_f] = existing.at(0_f);
        const auto added = apply_dataset_import(preview, existing, merge_mode_t::add);
        EXPECT_EQ((std::vector<Annotation>{box}), added.at(0_f));
        EXPECT_EQ((std::vector<Annotation>{box}), added.sources().at("input.mp4").at(100_f));
        const auto replaced = apply_dataset_import(preview, existing, merge_mode_t::replace);
        EXPECT_EQ(preview.annotations.at(0_f), replaced.at(0_f));
    }
}

TEST(DetectAnnotationExporter, ConvertsPoseToYoloAndPadsMissingKeypoints) {
    auto annotation = make_annotation(3, AnnotationType::POSE, {{100, 50, true}, {300, 150, true}});
    std::vector<std::string> keypoints{"nose", "tail", "left"};

    EXPECT_EQ("3 0.5 0.5 0.5 0.5 0.25 0.25 2 0.75 0.75 2 0 0 0",
              annotation_to_yolo({}, annotation, Size2(400, 200), keypoints));
}

TEST(DetectAnnotationExporter, PreservesSparseConfiguredKeypointIndices) {
    AnnotationMap annotations;
    annotations[0_f].push_back(make_annotation(0, AnnotationType::POSE, {{10, 10, true}, {20, 20, true}, {30, 30, true}, {40, 40, true}}));

    const auto names = default_keypoint_names(annotations, {{1, "head"}, {3, "tail"}});
    EXPECT_EQ(names, (std::vector<std::string>{"kp_0", "head", "kp_2", "tail"}));
}

TEST(DetectAnnotationExporter, BuildsYoloFrameMappingCsvWithSourceIndex) {
    Options options;
    options.source = file::PathArray::from_files({"current_video.mp4"});
    options.video_source_basename = "current_video.mp4";
    options.source_start = 100_f;

    const auto frame_10 = (file::Path("train") / "images" / "current_video_frame_000010.jpg").str();
    const auto frame_12 = (file::Path("train") / "images" / "current_video_frame_000012.jpg").str();
    EXPECT_EQ(std::string("image,video_source,source_index\n")
              + frame_10 + ",current_video.mp4,110\n"
              + frame_12 + ",current_video.mp4,112\n",
              build_frame_mapping_csv(options, {10_f, 12_f}));
}

TEST(DetectAnnotationDataset, DetectsFormatFromImportFileExtension) {
    EXPECT_EQ(annotation_dataset::format_t::yolo,
              annotation_dataset::format_from_dataset_file(file::Path("data.yaml")));
    EXPECT_EQ(annotation_dataset::format_t::yolo,
              annotation_dataset::format_from_dataset_file(file::Path("data.yml")));
    EXPECT_EQ(annotation_dataset::format_t::coco,
              annotation_dataset::format_from_dataset_file(file::Path("_annotations.coco.json")));
    EXPECT_FALSE(annotation_dataset::format_from_dataset_file(file::Path("labels.txt")));
}

TEST(DetectAnnotationImporter, AnnotationMapAcceptsFlatAndSourceNestedText) {
    auto flat = AnnotationMap::fromStr("{100:[[0,1,[[100,120],[200,300],[350,400]]]]}");
    ASSERT_TRUE(flat.contains(100_f));
    EXPECT_FALSE(flat.has_sources());

    AnnotationMap nested;
    nested.sources()["current_video.mp4"][100_f].push_back(make_annotation(0, AnnotationType::BOX, {{10, 10, true}, {20, 20, true}}));
    auto reparsed = AnnotationMap::fromStr(nested.toStr());
    ASSERT_TRUE(reparsed.has_sources());
    ASSERT_TRUE(reparsed.sources().contains("current_video.mp4"));
    ASSERT_TRUE(reparsed.sources().at("current_video.mp4").contains(100_f));
    ASSERT_TRUE(reparsed.contains(100_f));
}

TEST(DetectAnnotationExporter, BuildsCocoJsonForMixedAnnotationsAndBackgroundImages) {
    auto annotations = mixed_annotations();
    std::vector<Frame_t> frames{1_f, 2_f, 3_f, 5_f};
    auto json = build_coco_json({}, annotations, frames, Size2(100, 100), {"nose", "tail"});
    auto text = glz::write_json(json).value();

    EXPECT_NE(std::string::npos, text.find("\"file_name\":\"frame_000002.jpg\""));
    EXPECT_NE(std::string::npos, text.find("\"annotations\""));
    EXPECT_NE(std::string::npos, text.find("\"keypoints\""));
    EXPECT_NE(std::string::npos, text.find("\"categories\""));
}

TEST(DetectAnnotationExporter, BuildsCocoJsonForMixedAnnotationsAndBackgroundImagesUsesVideoPrefix) {
    auto annotations = mixed_annotations();
    std::vector<Frame_t> frames{1_f, 2_f, 3_f, 5_f};
    auto json = build_coco_json(file::PathArray::from_files({"/path/to/videoname.mp4"}), annotations, frames, Size2(100, 100), {"nose", "tail"});
    auto text = glz::write_json(json).value();

    EXPECT_NE(std::string::npos, text.find("\"file_name\":\"videoname_frame_000002.jpg\""));
    EXPECT_NE(std::string::npos, text.find("\"annotations\""));
    EXPECT_NE(std::string::npos, text.find("\"keypoints\""));
    EXPECT_NE(std::string::npos, text.find("\"categories\""));
}

TEST(DetectAnnotationExporter, ExportsUnlabeledPoseKeypointsAsZeroVisibility) {
    // Index 1 is an unlabeled keypoint, stored as an invalid (0,0) placeholder
    // (as produced by COCO/YOLO import of a keypoint with visibility 0).
    AnnotationMap annotations;
    annotations[1_f].push_back(make_annotation(0, AnnotationType::POSE, {{100, 50, true}, {0, 0, true}, {300, 150, true}}));
    const std::vector<std::string> keypoints{"a", "b", "c"};

    // YOLO: the unlabeled keypoint serializes as "0 0 0" and must not drag the
    // bounding box (the first four floats) to the image origin.
    EXPECT_EQ("0 0.5 0.5 0.5 0.5 0.25 0.25 2 0 0 0 0.75 0.75 2",
              annotation_to_yolo({}, annotations.at(1_f).front(), Size2(400, 200), keypoints));

    // COCO: same expectations as absolute-pixel x/y/visibility triples.
    auto json = build_coco_json({}, annotations, {1_f}, Size2(400, 200), keypoints);
    const auto& annotation = json.get_object().at("annotations").get_array().front().get_object();

    const auto& kpts = annotation.at("keypoints").get_array();
    ASSERT_EQ(9u, kpts.size());
    EXPECT_EQ(100, kpts.at(0).get_number());
    EXPECT_EQ(50, kpts.at(1).get_number());
    EXPECT_EQ(2, kpts.at(2).get_number());
    EXPECT_EQ(0, kpts.at(3).get_number());
    EXPECT_EQ(0, kpts.at(4).get_number());
    EXPECT_EQ(0, kpts.at(5).get_number());
    EXPECT_EQ(300, kpts.at(6).get_number());
    EXPECT_EQ(150, kpts.at(7).get_number());
    EXPECT_EQ(2, kpts.at(8).get_number());
    EXPECT_EQ(2, annotation.at("num_keypoints").get_number());

    const auto& bbox = annotation.at("bbox").get_array();
    ASSERT_EQ(4u, bbox.size());
    EXPECT_EQ(100, bbox.at(0).get_number());
    EXPECT_EQ(50, bbox.at(1).get_number());
    EXPECT_EQ(200, bbox.at(2).get_number());
    EXPECT_EQ(100, bbox.at(3).get_number());
}

TEST(DetectAnnotationExporter, SummarizesCountsAndBackgroundPercentage) {
    Options options;
    options.detect_format = ObjectDetectionFormat::boxes;
    options.annotations = mixed_annotations();
    options.keypoint_names = {"nose", "tail"};
    options.background_percent = 50.f;
    options.output_directory = file::Path("annotations");

    auto summary = summarize(options, 10_f, Size2(100, 100));

    EXPECT_TRUE(summary.can_export());
    EXPECT_EQ(1u, summary.annotated_frames);
    EXPECT_EQ(1u, summary.background_frames);
    EXPECT_EQ(2u, summary.total_images);
    EXPECT_EQ(1u, summary.counts.boxes);
    EXPECT_EQ(0u, summary.counts.segmentations);
    EXPECT_EQ(0u, summary.counts.poses);
}

TEST(DetectAnnotationExporter, SamplesBackgroundFramesDeterministicallyAndExcludesAnnotations) {
    auto annotations = mixed_annotations();

    auto first = sample_background_frames(annotations, 10_f, 4, 1337);
    auto second = sample_background_frames(annotations, 10_f, 4, 1337);

    EXPECT_EQ(first, second);
    EXPECT_EQ(4u, first.size());
    for(auto frame : first) {
        EXPECT_FALSE(annotations.contains(frame));
    }
    EXPECT_TRUE(std::is_sorted(first.begin(), first.end()));
}

TEST(DetectAnnotationExporter, RejectsInvalidKeypointNamesAndTooManyPosePoints) {
    Options options;
    options.detect_format = ObjectDetectionFormat::poses;
    options.annotations[1_f].push_back(make_annotation(0, AnnotationType::POSE, {{10, 10, true}, {20, 20, true}, {30, 30, true}}));
    options.keypoint_names = {"nose", "nose"};
    options.output_directory = file::Path("annotations");

    auto duplicate_summary = summarize(options, 10_f, Size2(100, 100));
    EXPECT_FALSE(duplicate_summary.can_export());

    options.keypoint_names = {"nose", "tail"};
    auto too_many_summary = summarize(options, 10_f, Size2(100, 100));
    EXPECT_FALSE(too_many_summary.can_export());
}

TEST(DetectAnnotationExporter, RejectsEmptyAnnotationsAndOutOfBoundsPoints) {
    Options empty;
    empty.detect_format = ObjectDetectionFormat::boxes;
    empty.output_directory = file::Path("annotations");
    EXPECT_FALSE(summarize(empty, 10_f, Size2(100, 100)).can_export());

    Options out_of_bounds;
    out_of_bounds.detect_format = ObjectDetectionFormat::boxes;
    out_of_bounds.annotations[1_f].push_back(make_annotation(0, AnnotationType::BOX, {{10, 10, true}, {200, 200, true}}));
    out_of_bounds.output_directory = file::Path("annotations");

    testing::internal::CaptureStdout();
    const auto summary = summarize(out_of_bounds, 10_f, Size2(100, 100));
    const auto output = testing::internal::GetCapturedStdout();

    EXPECT_FALSE(summary.can_export());
    ASSERT_EQ(1u, summary.errors.size());
    EXPECT_NE(std::string::npos, summary.errors.front().find("is out of image bounds"));
    EXPECT_TRUE(output.empty()) << output;
}

TEST(DetectAnnotationExporter, FailsPredictablyForMissingSource) {
    Options options;
    options.detect_format = ObjectDetectionFormat::boxes;
    options.annotations[1_f].push_back(make_annotation(0, AnnotationType::BOX, {{10, 10, true}, {20, 20, true}}));
    options.output_directory = file::Path("annotations");
    options.source = file::PathArray::from_files({"/tmp/trex_missing_annotation_source.mp4"});

    EXPECT_THROW((void)export_dataset(options), std::exception);
}

TEST(DetectAnnotationImporter, ParsesSupportedSourceIndexFilenameFormats) {
    const std::vector<std::string> names{
        "frame_000123.jpg",
        "frame-000123.jpg",
        "source_000123.jpg",
        "source-000123.jpg",
        "source_index_000123.jpg",
        "source-index-000123.jpg",
        "000123.jpg",
        "frame_000123_aug0.jpg",
        "0123_jpg.rf.d092af8a1bcf290c06af89399f4e46a4.jpg"
    };

    for(const auto& name : names) {
        auto parsed = parse_source_index_from_image_stem(name);
        ASSERT_TRUE(parsed.has_value()) << name << ": " << parsed.error;
        EXPECT_EQ(123_f, *parsed.source_index) << name;
    }
}

TEST(DetectAnnotationImporter, RejectsAmbiguousAndUnrecognizedSourceIndexFilenameFormats) {
    EXPECT_FALSE(parse_source_index_from_image_stem("frame_000123_000456.jpg").has_value());
    EXPECT_FALSE(parse_source_index_from_image_stem("image_000123.jpg").has_value());
    EXPECT_FALSE(parse_source_index_from_image_stem("frame_-1.jpg").has_value());
}

TEST(DetectAnnotationImporter, ImportsBoxesAndMapsSourceIndexThroughConversionStart) {
    auto root = make_temp_dataset("boxes");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames:\n  0: fish\n");
    write_file(root / "images" / "frame_000110.jpg");
    write_file(root / "labels" / "frame_000110.txt", "0 0.5 0.5 0.5 0.5\n");

    auto preview = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    ASSERT_FALSE(preview.warnings.empty());
    EXPECT_NE(std::string::npos, preview.warnings.front().find("No frame mapping CSV"));
    EXPECT_TRUE(preview.metadata.detect_format_changed);
    EXPECT_EQ(track::detect::ObjectDetectionFormat::boxes, preview.metadata.imported_detect_format);
    ASSERT_TRUE(preview.annotations.contains(10_f));
    ASSERT_EQ(1u, preview.annotations.at(10_f).size());
    const auto& annotation = preview.annotations.at(10_f).front();
    EXPECT_EQ(AnnotationType::BOX, annotation.type);
    ASSERT_EQ(4u, annotation.points.size());
    EXPECT_EQ(Annotation::Point_t(50, 25, true), annotation.points.at(0));
    EXPECT_EQ(Annotation::Point_t(150, 75, true), annotation.points.at(2));
}

TEST(DetectAnnotationImporter, ImportsSegmentationPolygons) {
    auto root = make_temp_dataset("segmentation");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "source-000101.jpg");
    write_file(root / "labels" / "source-000101.txt", "0 0 0 1 0 1 1 0 1\n");

    auto preview = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_TRUE(preview.metadata.detect_format_changed);
    EXPECT_EQ(track::detect::ObjectDetectionFormat::masks, preview.metadata.imported_detect_format);
    const auto& annotation = preview.annotations.at(1_f).front();
    EXPECT_EQ(AnnotationType::SEGMENTATION, annotation.type);
    ASSERT_EQ(4u, annotation.points.size());
    EXPECT_EQ(Annotation::Point_t(200, 100, true), annotation.points.at(2));
}

TEST(DetectAnnotationImporter, DoesNotSuggestDetectFormatForMixedImportedTypes) {
    auto root = make_temp_dataset("mixed_detect_format");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "frame_000100.jpg");
    write_file(root / "images" / "frame_000101.jpg");
    write_file(root / "labels" / "frame_000100.txt", "0 0.5 0.5 0.5 0.5\n");
    write_file(root / "labels" / "frame_000101.txt", "0 0 0 1 0 1 1 0 1\n");

    auto preview = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ(task_t::mixed, preview.task);
    EXPECT_FALSE(preview.metadata.detect_format_changed);
    EXPECT_EQ(track::detect::ObjectDetectionFormat::none, preview.metadata.imported_detect_format);
}

TEST(DetectAnnotationImporter, ImportsPoseWithKeypointMetadata) {
    auto root = make_temp_dataset("pose");
    write_file(root / "data.yaml",
               "path: .\ntrain: images\nnames: [fish]\nkpt_shape: [2, 3]\nkeypoint_names:\n  - nose\n  - tail\n");
    write_file(root / "images" / "source_index_000102.jpg");
    write_file(root / "labels" / "source_index_000102.txt", "0 0.5 0.5 0.2 0.2 0.1 0.2 2 0.3 0.4 0\n");

    auto preview = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_TRUE(preview.metadata.detect_format_changed);
    EXPECT_EQ(track::detect::ObjectDetectionFormat::poses, preview.metadata.imported_detect_format);
    EXPECT_TRUE(preview.metadata.keypoint_names_changed);
    EXPECT_EQ((std::map<size_t, std::string>{{0, "nose"}, {1, "tail"}}), preview.metadata.imported_keypoint_names);
    const auto& annotation = preview.annotations.at(2_f).front();
    EXPECT_EQ(AnnotationType::POSE, annotation.type);
    ASSERT_EQ(2u, annotation.points.size());
    EXPECT_EQ(Annotation::Point_t(20, 20, true), annotation.points.at(0));
    EXPECT_FALSE(annotation.points.at(1).valid());
}

TEST(DetectAnnotationImporter, ImportsYoloClassAndKeypointNamesFromDataYaml) {
    auto root = make_temp_dataset("yolo_metadata");
    write_file(root / "data.yaml",
               "path: .\n"
               "train: images\n"
               "names:\n"
               "  0: locust-98Nu\n"
               "  1: Locusta\n"
               "kpt_shape: [7, 3]\n"
               "keypoint_names:\n"
               "  - left_antenna\n"
               "  - head\n"
               "  - right_antenna\n"
               "  - QR\n"
               "  - tail\n"
               "  - left_hind\n"
               "  - right_hind\n");
    write_file(root / "images" / "frame_000100.jpg");
    write_file(root / "labels" / "frame_000100.txt",
               "1 0.5 0.5 0.5 0.5"
               " 0.1 0.1 2 0.2 0.2 2 0.3 0.3 2 0.4 0.4 2"
               " 0.5 0.5 2 0.6 0.6 2 0.7 0.7 2\n");

    auto preview = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    ASSERT_TRUE(preview.metadata.imported_class_names.contains(0));
    ASSERT_TRUE(preview.metadata.imported_class_names.contains(1));
    EXPECT_EQ("locust-98Nu", preview.metadata.imported_class_names.at(0));
    EXPECT_EQ("Locusta", preview.metadata.imported_class_names.at(1));
    EXPECT_EQ((blob::ObjectClass_t{{0, "locust-98Nu"}, {1, "Locusta"}}), preview.metadata.imported_class_names);
    EXPECT_EQ((std::map<size_t, std::string>{{0, "left_antenna"}, {1, "head"}, {2, "right_antenna"}, {3, "QR"}, {4, "tail"}, {5, "left_hind"}, {6, "right_hind"}}),
              preview.metadata.imported_keypoint_names);
    ASSERT_TRUE(preview.annotations.contains(0_f));
    EXPECT_EQ("Locusta", preview.metadata.imported_class_names.at(preview.annotations.at(0_f).front().clid));
}

TEST(DetectAnnotationImporter, UsesCsvMappingForArbitraryImageNames) {
    auto root = make_temp_dataset("csv");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "arbitrary_name.jpg");
    write_file(root / "labels" / "arbitrary_name.txt", "0 0.5 0.5 0.5 0.5\n");
    write_file(root / "mapping.csv", "image,video_source,source_index\narbitrary_name.jpg,current_video.mp4,112\n");

    auto options = default_import_options(root / "data.yaml");
    options.frame_mapping_csv = root / "mapping.csv";
    options.current_source_basename = "current_video.mp4";
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ(1u, preview.mapped_from_csv);
    EXPECT_TRUE(preview.annotations.contains(12_f));
}

TEST(DetectAnnotationImporter, UsesWindowsSeparatorsInCsvMapping) {
    auto root = make_temp_dataset("csv_windows_separators");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "arbitrary_name.jpg");
    write_file(root / "labels" / "arbitrary_name.txt", "0 0.5 0.5 0.5 0.5\n");
    write_file(root / "mapping.csv",
               "image,video_source,source_index\nimages\\arbitrary_name.jpg,current_video.mp4,112\n");

    auto options = default_import_options(root / "data.yaml");
    options.frame_mapping_csv = root / "mapping.csv";
    options.current_source_basename = "current_video.mp4";
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ(1u, preview.mapped_from_csv);
    EXPECT_TRUE(preview.annotations.contains(12_f));
}

TEST(DetectAnnotationImporter, UsesSplitRelativeCsvMappingBeforeBasenameFallback) {
    auto root = make_temp_dataset("csv_split_paths");
    write_file(root / "data.yaml", "path: .\ntrain: train/images\nval: val/images\nnames: [fish]\n");
    write_file(root / "train" / "images" / "duplicate.jpg");
    write_file(root / "val" / "images" / "duplicate.jpg");
    write_file(root / "train" / "labels" / "duplicate.txt", "0 0.25 0.25 0.2 0.2\n");
    write_file(root / "val" / "labels" / "duplicate.txt", "0 0.75 0.75 0.2 0.2\n");
    const auto train_image = (file::Path("train") / "images" / "duplicate.jpg").str();
    const auto val_image = (file::Path("val") / "images" / "duplicate.jpg").str();
    write_file(root / "mapping.csv",
               std::string("image,video_source,source_index\n")
               + train_image + ",current_video.mp4,112\n"
               + val_image + ",current_video.mp4,113\n");

    auto options = default_import_options(root / "data.yaml");
    options.frame_mapping_csv = root / "mapping.csv";
    options.current_source_basename = "current_video.mp4";
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ(2u, preview.mapped_from_csv);
    EXPECT_TRUE(preview.annotations.contains(12_f));
    EXPECT_TRUE(preview.annotations.contains(13_f));
    EXPECT_EQ(Annotation::Point_t(30, 15, true), preview.annotations.at(12_f).front().points.at(0));
    EXPECT_EQ(Annotation::Point_t(130, 65, true), preview.annotations.at(13_f).front().points.at(0));
}

TEST(DetectAnnotationImporter, UsesAbsoluteImagePathInCsvMapping) {
    auto root = make_temp_dataset("csv_absolute_paths");
    write_file(root / "data.yaml", "path: .\ntrain: train/images\nnames: [fish]\n");
    auto image = root / "train" / "images" / "absolute_name.jpg";
    write_file(image);
    write_file(root / "train" / "labels" / "absolute_name.txt", "0 0.5 0.5 0.5 0.5\n");
    write_file(root / "mapping.csv",
               std::string("image,video_source,source_index\n")
               + image.str() + ",current_video.mp4,112\n");

    auto options = default_import_options(root / "data.yaml");
    options.frame_mapping_csv = root / "mapping.csv";
    options.current_source_basename = "current_video.mp4";
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ(1u, preview.mapped_from_csv);
    EXPECT_TRUE(preview.annotations.contains(12_f));
}

TEST(DetectAnnotationImporter, WarnsAndKeepsSourceAnnotationsOutsideConvertedRange) {
    auto root = make_temp_dataset("outside_range");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "source_index_000099.jpg");
    write_file(root / "images" / "source_index_000151.jpg");
    write_file(root / "labels" / "source_index_000099.txt", "0 0.5 0.5 0.5 0.5\n");
    write_file(root / "labels" / "source_index_000151.txt", "0 0.5 0.5 0.5 0.5\n");

    auto preview = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_TRUE(preview.errors.empty()) << Meta::toStr(preview.errors);
    EXPECT_GE(preview.warnings.size(), 2u);
    EXPECT_TRUE(preview.annotations.empty());
    ASSERT_TRUE(preview.source_annotations.contains("current"));
    EXPECT_TRUE(preview.source_annotations.at("current").contains(99_f));
    EXPECT_TRUE(preview.source_annotations.at("current").contains(151_f));
}

TEST(DetectAnnotationImporter, FiltersCsvRowsByCurrentVideoSource) {
    auto root = make_temp_dataset("csv_sources");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "current_image.jpg");
    write_file(root / "images" / "other_image.jpg");
    write_file(root / "labels" / "current_image.txt", "0 0.5 0.5 0.5 0.5\n");
    write_file(root / "labels" / "other_image.txt", "0 0.5 0.5 0.5 0.5\n");
    write_file(root / "mapping.csv",
               "image,video_source,source_index\n"
               "current_image.jpg,current_video.mp4,112\n"
               "other_image.jpg,other_video.mp4,113\n");

    auto options = default_import_options(root / "data.yaml");
    options.frame_mapping_csv = root / "mapping.csv";
    options.current_source_basename = "current_video.mp4";
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ(2u, preview.mapped_from_csv);
    EXPECT_EQ(1u, preview.skipped_other_sources);
    EXPECT_EQ("current_video.mp4", preview.auto_source_basename);
    EXPECT_EQ("current_video.mp4", preview.selected_source_basename);
    ASSERT_EQ(2u, preview.source_choices.size());
    EXPECT_TRUE(preview.annotations.contains(12_f));
    EXPECT_FALSE(preview.annotations.contains(13_f));
    ASSERT_TRUE(preview.source_annotations.contains("current_video.mp4"));
    ASSERT_TRUE(preview.source_annotations.contains("other_video.mp4"));
    EXPECT_TRUE(preview.source_annotations.at("current_video.mp4").contains(112_f));
    EXPECT_TRUE(preview.source_annotations.at("other_video.mp4").contains(113_f));

    options.selected_source_basename = "other_video.mp4";
    auto overridden = preview_yolo_import(options, import_scope_t::all_videos);
    ASSERT_TRUE(overridden.can_import()) << Meta::toStr(overridden.errors);
    EXPECT_TRUE(overridden.annotations.contains(13_f));
    EXPECT_FALSE(overridden.annotations.contains(12_f));
}

TEST(DetectAnnotationImporter, RequiresVideoSourceColumnInCsvMapping) {
    auto root = make_temp_dataset("csv_missing_source");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "arbitrary_name.jpg");
    write_file(root / "labels" / "arbitrary_name.txt", "0 0.5 0.5 0.5 0.5\n");
    write_file(root / "mapping.csv", "image,source_index\narbitrary_name.jpg,112\n");

    auto options = default_import_options(root / "data.yaml");
    options.frame_mapping_csv = root / "mapping.csv";
    options.current_source_basename = "current_video.mp4";
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    EXPECT_FALSE(preview.errors.empty());
}

TEST(DetectAnnotationImporter, StripsCurrentVideoPrefixBeforeParsingFrameIndex) {
    auto root = make_temp_dataset("video_prefix");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "cam2024_run7_frame_000110.jpg");
    write_file(root / "images" / "other_video_frame_000111.jpg");
    write_file(root / "labels" / "cam2024_run7_frame_000110.txt", "0 0.5 0.5 0.5 0.5\n");
    write_file(root / "labels" / "other_video_frame_000111.txt", "0 0.5 0.5 0.5 0.5\n");

    auto options = default_import_options(root / "data.yaml");
    options.current_source_basename = "cam2024_run7.mp4";
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ(2u, preview.mapped_from_filenames);
    EXPECT_EQ(1u, preview.skipped_other_sources);
    EXPECT_TRUE(preview.annotations.contains(10_f));
    EXPECT_FALSE(preview.annotations.contains(11_f));
}

TEST(DetectAnnotationImporter, AutoDetectsAndOverridesSourceFileFromFilenames) {
    auto root = make_temp_dataset("source_choice");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "current_video_frame_000112.jpg");
    write_file(root / "images" / "other_video_frame_000113.jpg");
    write_file(root / "labels" / "current_video_frame_000112.txt", "0 0.5 0.5 0.5 0.5\n");
    write_file(root / "labels" / "other_video_frame_000113.txt", "0 0.5 0.5 0.5 0.5\n");

    auto options = default_import_options(root / "data.yaml");
    options.current_source_basename = "current_video.mp4";
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ("current_video", preview.auto_source_basename);
    EXPECT_EQ("current_video", preview.selected_source_basename);
    ASSERT_EQ(2u, preview.source_choices.size());
    EXPECT_TRUE(preview.annotations.contains(12_f));
    EXPECT_FALSE(preview.annotations.contains(13_f));
    EXPECT_TRUE(preview.source_annotations.at("other_video").contains(113_f));

    options.selected_source_basename = "other_video";
    auto overridden = preview_yolo_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(overridden.can_import()) << Meta::toStr(overridden.errors);
    EXPECT_EQ("current_video", overridden.auto_source_basename);
    EXPECT_EQ("other_video", overridden.selected_source_basename);
    EXPECT_FALSE(overridden.annotations.contains(12_f));
    EXPECT_TRUE(overridden.annotations.contains(13_f));
}

TEST(DetectAnnotationImporter, StripsEncodedVideoExtensionPrefixBeforeParsingFrameIndex) {
    auto root = make_temp_dataset("encoded_video_prefix");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "20250129_hexbug_5_long_mp4-0086_jpg.rf.d092af8a1bcf290c06af89399f4e46a4.jpg");
    write_file(root / "labels" / "20250129_hexbug_5_long_mp4-0086_jpg.rf.d092af8a1bcf290c06af89399f4e46a4.txt", "0 0.5 0.5 0.5 0.5\n");

    auto options = default_import_options(root / "data.yaml");
    options.current_source_basename = "20250129_hexbug_5_long.mp4";
    options.source_start = 0_f;
    options.source_end = 200_f;
    options.converted_length = 200_f;
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ(1u, preview.mapped_from_filenames);
    EXPECT_TRUE(preview.annotations.contains(86_f));
}

TEST(DetectAnnotationImporter, KeepsPlainFrameNamesWhenCurrentVideoSourceIsKnown) {
    auto root = make_temp_dataset("plain_with_source");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "frame_000110.jpg");
    write_file(root / "labels" / "frame_000110.txt", "0 0.5 0.5 0.5 0.5\n");

    auto options = default_import_options(root / "data.yaml");
    options.current_source_basename = "current_video.mp4";
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ(1u, preview.mapped_from_filenames);
    EXPECT_EQ(0u, preview.skipped_other_sources);
    EXPECT_TRUE(preview.annotations.contains(10_f));
}

TEST(DetectAnnotationImporter, BlocksImportAndRequestsCsvWhenNoImagesMap) {
    auto root = make_temp_dataset("no_mapping");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "other_video_arbitrary_name.jpg");
    write_file(root / "labels" / "other_video_arbitrary_name.txt", "0 0.5 0.5 0.5 0.5\n");

    auto options = default_import_options(root / "data.yaml");
    options.current_source_basename = "current_video.mp4";
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    EXPECT_FALSE(preview.can_import());
    ASSERT_FALSE(preview.errors.empty());
    EXPECT_NE(std::string::npos, preview.errors.back().find("CSV mapping"));
}

TEST(DetectAnnotationImporter, ReportsMissingDataYamlAndMalformedLabels) {
    auto root = make_temp_dataset("malformed");
    const auto missing_options = default_import_options(root / "data.yaml");

    testing::internal::CaptureStdout();
    const auto missing = preview_yolo_import(missing_options, import_scope_t::all_videos);
    const auto output = testing::internal::GetCapturedStdout();

    EXPECT_FALSE(missing.can_import());
    ASSERT_EQ(1u, missing.errors.size());
    EXPECT_NE(std::string::npos, missing.errors.front().find("Cannot find data.yaml"));
    EXPECT_TRUE(output.empty()) << output;

    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "frame_000100.jpg");
    write_file(root / "labels" / "frame_000100.txt", "0 0.5 nope 0.5 0.5\n");

    auto malformed = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);
    EXPECT_FALSE(malformed.warnings.empty());
}

TEST(DetectAnnotationImporter, AppliesAddAndReplaceModesWithRenumberedUids) {
    auto root = make_temp_dataset("merge");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\n");
    write_file(root / "images" / "frame_000110.jpg");
    write_file(root / "labels" / "frame_000110.txt", "0 0.5 0.5 0.5 0.5\n");

    auto preview = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);
    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);

    AnnotationMap existing;
    existing[10_f].push_back(make_annotation(1, AnnotationType::BOX, {{0, 0, true}, {10, 0, true}, {10, 10, true}, {0, 10, true}}));

    auto added = apply_dataset_import(preview, existing, merge_mode_t::add);
    ASSERT_EQ(2u, added.at(10_f).size());
    EXPECT_EQ(0u, added.at(10_f).at(0).uid);
    EXPECT_EQ(1u, added.at(10_f).at(1).uid);

    auto replaced = apply_dataset_import(preview, existing, merge_mode_t::replace);
    ASSERT_EQ(1u, replaced.at(10_f).size());
    EXPECT_EQ(0u, replaced.at(10_f).front().uid);
    EXPECT_EQ(0u, replaced.at(10_f).front().clid);
}

TEST(DetectAnnotationImporter, AppliesSourceAnnotationsInsideAnnotationMapWithRenumberedUids) {
    ImportPreview preview;
    preview.annotations[1_f].push_back(make_annotation(0, AnnotationType::BOX, {{0, 0, true}, {10, 10, true}}));
    preview.source_annotations["current_video.mp4"][101_f].push_back(make_annotation(0, AnnotationType::BOX, {{0, 0, true}, {10, 10, true}}));
    preview.source_annotations["other_video.mp4"][202_f].push_back(make_annotation(1, AnnotationType::BOX, {{5, 5, true}, {15, 15, true}}));

    AnnotationMap existing;
    existing.sources()["other_video.mp4"][202_f].push_back(make_annotation(2, AnnotationType::BOX, {{1, 1, true}, {2, 2, true}}));

    auto added = apply_dataset_import(preview, existing, merge_mode_t::add);
    ASSERT_EQ(2u, added.sources().at("other_video.mp4").at(202_f).size());
    EXPECT_EQ(0u, added.sources().at("other_video.mp4").at(202_f).at(0).uid);
    EXPECT_EQ(1u, added.sources().at("other_video.mp4").at(202_f).at(1).uid);
    EXPECT_TRUE(added.sources().at("current_video.mp4").contains(101_f));

    auto replaced = apply_dataset_import(preview, existing, merge_mode_t::replace);
    ASSERT_EQ(1u, replaced.sources().at("other_video.mp4").at(202_f).size());
    EXPECT_EQ(1u, replaced.sources().at("other_video.mp4").at(202_f).front().clid);
}

TEST(DetectAnnotationImporter, ReportsMetadataDifferencesInPreview) {
    auto root = make_temp_dataset("metadata");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames:\n  0: imported\n");
    write_file(root / "images" / "frame_000100.jpg");
    write_file(root / "labels" / "frame_000100.txt", "0 0.5 0.5 0.5 0.5\n");

    auto options = default_import_options(root / "data.yaml");
    options.current_class_names = blob::MaybeObjectClass_t{blob::ObjectClass_t{{0, "current"}}};
    auto preview = preview_yolo_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_TRUE(preview.metadata.class_names_changed);
    ASSERT_FALSE(preview.warnings.empty());
}

TEST(DetectAnnotationImporter, ImportsCocoBoundingBoxes) {
    auto root = make_temp_dataset("coco_boxes");
    write_file(root / "_annotations.coco.json",
               R"({"images":[{"id":1,"file_name":"frame_000110.jpg","width":200,"height":100}],)"
               R"("annotations":[{"id":1,"image_id":1,"category_id":0,"bbox":[50,25,100,50],"area":5000,"iscrowd":0}],)"
               R"("categories":[{"id":0,"name":"fish"}]})");

    auto options = default_import_options(root / "_annotations.coco.json");
    options.format = annotation_dataset::format_t::coco;
    auto preview = preview_coco_import(options);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    ASSERT_TRUE(preview.annotations.contains(10_f));
    EXPECT_TRUE(preview.metadata.detect_format_changed);
    EXPECT_EQ(track::detect::ObjectDetectionFormat::boxes, preview.metadata.imported_detect_format);
    const auto& annotation = preview.annotations.at(10_f).front();
    EXPECT_EQ(AnnotationType::BOX, annotation.type);
    ASSERT_EQ(4u, annotation.points.size());
    EXPECT_EQ(Annotation::Point_t(50, 25, true), annotation.points.at(0));
    EXPECT_EQ(Annotation::Point_t(150, 75, true), annotation.points.at(2));
    EXPECT_TRUE(preview.metadata.class_names_changed);
}

TEST(DetectAnnotationImporter, ImportsCocoWithCurrentVideoPrefixFrameNames) {
    auto root = make_temp_dataset("coco_video_prefix");
    write_file(root / "_annotations.coco.json",
               R"({"images":[{"id":1,"file_name":"20250129_hexbug_5_long_mp4-0086_jpg.rf.d092af8a1bcf290c06af89399f4e46a4.jpg","width":200,"height":100}],)"
               R"("annotations":[{"id":1,"image_id":1,"category_id":0,"bbox":[50,25,100,50],"area":5000,"iscrowd":0}],)"
               R"("categories":[{"id":0,"name":"fish"}]})");

    auto options = default_import_options(root / "_annotations.coco.json");
    options.format = annotation_dataset::format_t::coco;
    options.current_source_basename = "20250129_hexbug_5_long.mp4";
    options.source_start = 0_f;
    options.source_end = 200_f;
    options.converted_length = 200_f;
    auto preview = preview_coco_import(options);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ(1u, preview.mapped_from_filenames);
    EXPECT_TRUE(preview.annotations.contains(86_f));
}

TEST(DetectAnnotationImporter, ImportsCocoWithCsvVideoSourceMapping) {
    auto root = make_temp_dataset("coco_csv_sources");
    write_file(root / "_annotations.coco.json",
               R"({"images":[)"
               R"({"id":1,"file_name":"current_image.jpg","width":200,"height":100},)"
               R"({"id":2,"file_name":"other_image.jpg","width":200,"height":100}],)"
               R"("annotations":[)"
               R"({"id":1,"image_id":1,"category_id":0,"bbox":[50,25,100,50],"area":5000,"iscrowd":0},)"
               R"({"id":2,"image_id":2,"category_id":0,"bbox":[50,25,100,50],"area":5000,"iscrowd":0}],)"
               R"("categories":[{"id":0,"name":"fish"}]})");
    write_file(root / "mapping.csv",
               "image,video_source,source_index\n"
               "current_image.jpg,current_video.mp4,112\n"
               "other_image.jpg,other_video.mp4,113\n");

    auto options = default_import_options(root / "_annotations.coco.json");
    options.format = annotation_dataset::format_t::coco;
    options.frame_mapping_csv = root / "mapping.csv";
    options.current_source_basename = "current_video.mp4";
    auto preview = preview_coco_import(options);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_EQ(2u, preview.mapped_from_csv);
    EXPECT_EQ(1u, preview.skipped_other_sources);
    EXPECT_TRUE(preview.annotations.contains(12_f));
    EXPECT_FALSE(preview.annotations.contains(13_f));
    EXPECT_TRUE(preview.source_annotations.at("current_video.mp4").contains(112_f));
    EXPECT_TRUE(preview.source_annotations.at("other_video.mp4").contains(113_f));

    auto current = preview_dataset_import(options, import_scope_t::current_video);
    ASSERT_TRUE(current.can_import()) << Meta::toStr(current.errors);
    ASSERT_EQ(1u, current.source_annotations.size());
    EXPECT_TRUE(current.source_annotations.at("current_video.mp4").contains(112_f));

    options.source_end = 110_f;
    current = preview_dataset_import(options, import_scope_t::current_video);
    EXPECT_TRUE(current.errors.empty()) << Meta::toStr(current.errors);
    EXPECT_TRUE(current.annotations.empty());
    EXPECT_TRUE(current.source_annotations.empty());
    EXPECT_FALSE(current.can_import());
}

TEST(DetectAnnotationImporter, ResolvesCocoCsvPathsBeforeDuplicateBasenames) {
    auto root = make_temp_dataset("coco_csv_split_paths");
    write_file(root / "mapping.csv",
               "image,video_source,source_index\n"
               "duplicate.jpg,current_video.mp4,114\n"
               "train/duplicate.jpg,current_video.mp4,112\n"
               "val/duplicate.jpg,current_video.mp4,113\n");

    for(const auto* split : {"train", "val"}) {
        SCOPED_TRACE(split);
        const auto dataset = root / split / "_annotations.coco.json";
        write_file(dataset,
                   R"({"images":[{"id":1,"file_name":"duplicate.jpg","width":200,"height":100}],)"
                   R"("annotations":[{"id":1,"image_id":1,"category_id":0,"bbox":[50,25,100,50]}],)"
                   R"("categories":[{"id":0,"name":"fish"}]})");

        auto options = default_import_options(dataset);
        options.format = annotation_dataset::format_t::coco;
        options.frame_mapping_csv = root / "mapping.csv";
        options.current_source_basename = "current_video.mp4";
        auto preview = preview_coco_import(options);

        ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
        EXPECT_EQ(1u, preview.mapped_from_csv);
        ASSERT_EQ(1u, preview.annotations.size());
        EXPECT_TRUE(preview.annotations.contains(std::string_view(split) == "train" ? 12_f : 13_f));
    }
}

TEST(DetectAnnotationImporter, ImportsCocoClassAndKeypointNamesFromRoboflowStyleJson) {
    auto root = make_temp_dataset("coco_metadata");
    write_file(root / "_annotations.coco.json",
               R"({"images":[{"id":0,"file_name":"LEMRA02-MaNa-20250117143515-0-0082_jpg.rf.1dcffa832c7739c8a764a25d72b5116a.jpg","height":3000,"width":4096,"extra":{"name":"LEMRA02-MaNa-20250117143515-0-0082.jpg"}}],)"
               R"("annotations":[{"id":1,"image_id":0,"category_id":1,"bbox":[1323.13,1368.8,176.96,130.07],"iscrowd":0,"area":23017.187,"segmentation":[],"keypoints":[1400.784,1399.544,2,1418.989,1412.774,2,1440.947,1404.65,2,1416.332,1430.438,2,1405.406,1480.5,2,1388.956,1451.137,2,1432.749,1453.945,2],"num_keypoints":7}],)"
               R"("categories":[{"id":0,"name":"locust-98Nu","supercategory":"none"},{"id":1,"name":"Locusta","supercategory":"locust-98Nu","keypoints":["left_antenna","head","right_antenna","QR","tail","left_hind","right_hind"],"skeleton":[[1,2],[3,2],[2,4],[4,5],[6,4],[4,7]]}]})");

    auto options = default_import_options(root / "_annotations.coco.json");
    options.format = annotation_dataset::format_t::coco;
    options.current_source_basename = "LEMRA02-MaNa-20250117143515-0.mp4";
    options.source_start = 0_f;
    options.source_end = 200_f;
    options.converted_length = 200_f;
    auto preview = preview_coco_import(options);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_TRUE(preview.annotations.contains(82_f));
    ASSERT_TRUE(preview.metadata.imported_class_names.contains(0));
    ASSERT_TRUE(preview.metadata.imported_class_names.contains(1));
    EXPECT_EQ("locust-98Nu", preview.metadata.imported_class_names.at(0));
    EXPECT_EQ("Locusta", preview.metadata.imported_class_names.at(1));
    EXPECT_EQ((blob::ObjectClass_t{{0, "locust-98Nu"}, {1, "Locusta"}}), preview.metadata.imported_class_names);
    EXPECT_EQ((std::map<size_t, std::string>{{0, "left_antenna"}, {1, "head"}, {2, "right_antenna"}, {3, "QR"}, {4, "tail"}, {5, "left_hind"}, {6, "right_hind"}}),
              preview.metadata.imported_keypoint_names);
    EXPECT_EQ("Locusta", preview.metadata.imported_class_names.at(preview.annotations.at(82_f).front().clid));
    EXPECT_EQ(AnnotationType::POSE, preview.annotations.at(82_f).front().type);
}

TEST(DetectAnnotationImporter, ImportsCocoPoseKeypointsAsAbsoluteXyvPixels) {
    auto root = make_temp_dataset("coco_absolute_keypoints");
    write_file(root / "_annotations.coco.json",
               R"({"images":[{"id":4,"file_name":"source_index_000004.jpg","width":4096,"height":3000}],)"
               R"("annotations":[{"id":28,"image_id":4,"category_id":1,"bbox":[2422,1645,164.19,169.46],"iscrowd":0,"area":27823.637,"segmentation":[],"keypoints":[2541.648,1649.159,2,2550.091,1689.419,2,2582.677,1685.275,2,2525.799,1711.029,2,2425.996,1796.538,2,2472.061,1742.661,2,2485.391,1769.304,2],"num_keypoints":7}],)"
               R"("categories":[{"id":1,"name":"Locusta","keypoints":["left_antenna","head","right_antenna","QR","tail","left_hind","right_hind"],"skeleton":[[1,2],[3,2],[2,4],[4,5],[6,4],[4,7]]}]})");

    auto options = default_import_options(root / "_annotations.coco.json");
    options.format = annotation_dataset::format_t::coco;
    options.video_size = Size2(4096, 3000);
    options.source_start = 0_f;
    options.source_end = 10_f;
    options.converted_length = 10_f;

    auto preview = preview_coco_import(options);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    const auto& annotation = preview.annotations.at(4_f).front();
    EXPECT_EQ(AnnotationType::POSE, annotation.type);
    ASSERT_EQ(7u, annotation.points.size());
    EXPECT_EQ(Annotation::Point_t(2542, 1649, true), annotation.points.at(0));
    EXPECT_EQ(Annotation::Point_t(2550, 1689, true), annotation.points.at(1));
    EXPECT_EQ(Annotation::Point_t(2583, 1685, true), annotation.points.at(2));
    EXPECT_EQ(Annotation::Point_t(2526, 1711, true), annotation.points.at(3));
    EXPECT_EQ(Annotation::Point_t(2426, 1797, true), annotation.points.at(4));
    EXPECT_EQ(Annotation::Point_t(2472, 1743, true), annotation.points.at(5));
    EXPECT_EQ(Annotation::Point_t(2485, 1769, true), annotation.points.at(6));

    options.video_size = Size2(2048, 1500);
    auto unchanged = preview_coco_import(options);

    ASSERT_TRUE(unchanged.can_import()) << Meta::toStr(unchanged.errors);
    const auto& unchanged_annotation = unchanged.annotations.at(4_f).front();
    ASSERT_EQ(7u, unchanged_annotation.points.size());
    EXPECT_EQ(Annotation::Point_t(2542, 1649, true), unchanged_annotation.points.at(0));
    EXPECT_EQ(Annotation::Point_t(2426, 1797, true), unchanged_annotation.points.at(4));

    ASSERT_TRUE(preview.metadata.imported_skeletons);
    auto skeleton = preview.metadata.imported_skeletons->get("Locusta");
    ASSERT_TRUE(skeleton);
    ASSERT_EQ(6u, skeleton->connections().size());
    EXPECT_EQ(0u, skeleton->connections().at(0).from);
    EXPECT_EQ(1u, skeleton->connections().at(0).to);
    EXPECT_EQ(2u, skeleton->connections().at(1).from);
    EXPECT_EQ(1u, skeleton->connections().at(1).to);
}

TEST(DetectAnnotationImporter, ImportsCocoSegmentationPolygons) {
    auto root = make_temp_dataset("coco_segmentation");
    write_file(root / "_annotations.coco.json",
               R"({"images":[{"id":1,"file_name":"source-000101.jpg","width":200,"height":100}],)"
               R"("annotations":[{"id":1,"image_id":1,"category_id":0,"segmentation":[[0,0,200,0,200,100,0,100]],"bbox":[0,0,200,100],"area":20000,"iscrowd":0}],)"
               R"("categories":[{"id":0,"name":"fish"}]})");

    auto options = default_import_options(root / "_annotations.coco.json");
    options.format = annotation_dataset::format_t::coco;
    auto preview = preview_dataset_import(options, import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_TRUE(preview.metadata.detect_format_changed);
    EXPECT_EQ(track::detect::ObjectDetectionFormat::masks, preview.metadata.imported_detect_format);
    const auto& annotation = preview.annotations.at(1_f).front();
    EXPECT_EQ(AnnotationType::SEGMENTATION, annotation.type);
    ASSERT_EQ(4u, annotation.points.size());
    EXPECT_EQ(Annotation::Point_t(200, 100, true), annotation.points.at(2));
}

TEST(DetectAnnotationImporter, ImportsCocoPoseAndKeypointMetadata) {
    auto root = make_temp_dataset("coco_pose");
    write_file(root / "_annotations.coco.json",
               R"({"images":[{"id":1,"file_name":"source_index_000102.jpg","width":200,"height":100}],)"
               R"("annotations":[{"id":1,"image_id":1,"category_id":0,"bbox":[20,20,60,40],"keypoints":[20,20,2,60,40,0],"num_keypoints":1,"area":2400,"iscrowd":0}],)"
               R"("categories":[{"id":0,"name":"fish","keypoints":["nose","tail"],"skeleton":[]}]})");

    auto options = default_import_options(root / "_annotations.coco.json");
    options.format = annotation_dataset::format_t::coco;
    auto preview = preview_coco_import(options);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    EXPECT_TRUE(preview.metadata.detect_format_changed);
    EXPECT_EQ(track::detect::ObjectDetectionFormat::poses, preview.metadata.imported_detect_format);
    EXPECT_TRUE(preview.metadata.keypoint_names_changed);
    EXPECT_EQ((std::map<size_t, std::string>{{0, "nose"}, {1, "tail"}}), preview.metadata.imported_keypoint_names);
    const auto& annotation = preview.annotations.at(2_f).front();
    EXPECT_EQ(AnnotationType::POSE, annotation.type);
    ASSERT_EQ(2u, annotation.points.size());
    EXPECT_EQ(Annotation::Point_t(20, 20, true), annotation.points.at(0));
    EXPECT_FALSE(annotation.points.at(1).valid());
}

TEST(DetectAnnotationImporter, RejectsUnsupportedCocoRleSegmentation) {
    auto root = make_temp_dataset("coco_rle");
    write_file(root / "_annotations.coco.json",
               R"({"images":[{"id":1,"file_name":"frame_000100.jpg","width":200,"height":100}],)"
               R"("annotations":[{"id":1,"image_id":1,"category_id":0,"segmentation":{"counts":"abc","size":[100,200]},"area":10,"iscrowd":1}],)"
               R"("categories":[{"id":0,"name":"fish"}]})");

    auto options = default_import_options(root / "_annotations.coco.json");
    options.format = annotation_dataset::format_t::coco;
    auto preview = preview_coco_import(options);

    EXPECT_FALSE(preview.errors.empty());
    EXPECT_TRUE(preview.annotations.empty());
    EXPECT_TRUE(preview.source_annotations.empty());
    EXPECT_EQ(0u, preview.counts.empties);
}

TEST(DetectAnnotationImporter, RoundTripsCocoUnlabeledKeypointVisibility) {
    // The middle keypoint is unlabeled (visibility 0). Import must keep it as an
    // invalid placeholder so the indices stay aligned with the schema/skeleton,
    // and a subsequent export must keep that slot unlabeled rather than emitting
    // a spurious visible keypoint at the image origin.
    auto root = make_temp_dataset("coco_roundtrip_kp");
    write_file(root / "_annotations.coco.json",
               R"({"images":[{"id":3,"file_name":"source_index_000003.jpg","width":400,"height":200}],)"
               R"("annotations":[{"id":7,"image_id":3,"category_id":0,"bbox":[100,50,200,100],"iscrowd":0,"area":20000,"segmentation":[],"keypoints":[100,50,2,0,0,0,300,150,2],"num_keypoints":2}],)"
               R"("categories":[{"id":0,"name":"fish","keypoints":["a","b","c"],"skeleton":[[1,3]]}]})");

    auto options = default_import_options(root / "_annotations.coco.json");
    options.format = annotation_dataset::format_t::coco;
    options.video_size = Size2(400, 200);
    options.source_start = 0_f;
    options.source_end = 10_f;
    options.converted_length = 10_f;
    auto preview = preview_coco_import(options);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
    const auto& imported = preview.annotations.at(3_f).front();
    ASSERT_EQ(3u, imported.points.size());
    EXPECT_TRUE(imported.points.at(0).valid());
    EXPECT_FALSE(imported.points.at(1).valid());
    EXPECT_TRUE(imported.points.at(2).valid());

    auto json = build_coco_json({}, preview.annotations, {3_f}, Size2(400, 200),
                                default_keypoint_names(preview.annotations, preview.metadata.imported_keypoint_names));
    const auto& annotation = json.get_object().at("annotations").get_array().front().get_object();
    const auto& kpts = annotation.at("keypoints").get_array();
    ASSERT_EQ(9u, kpts.size());
    EXPECT_EQ(2, kpts.at(2).get_number());
    EXPECT_EQ(0, kpts.at(5).get_number());
    EXPECT_EQ(2, kpts.at(8).get_number());
    EXPECT_EQ(2, annotation.at("num_keypoints").get_number());

    const auto& bbox = annotation.at("bbox").get_array();
    ASSERT_EQ(4u, bbox.size());
    EXPECT_EQ(100, bbox.at(0).get_number());
    EXPECT_EQ(50, bbox.at(1).get_number());
}

TEST(DetectAnnotationImporter, RejectsYoloPixelLocationsAtOuterImageBoundary) {
    auto root = make_temp_dataset("yolo_pixel_boundary");
    write_file(root / "images" / "frame_000100.jpg");
    struct Case {
        const char* description;
        const char* xy;
        bool can_import;
    };
    // In a 200 x 100 image, normalized coordinates are rounded to pixels.
    // The last valid pixel is (199, 99).
    constexpr Case cases[] {
        {"Last valid pixel", "0.995 0.99", true},
        {"Right boundary", "1 0.99", false},
        {"Bottom boundary", "0.995 1", false},
        {"Rounds onto the right boundary", "0.999 0.99", false},
        {"Rounds onto the bottom boundary", "0.995 0.999", false}
    };
    for(auto type : {AnnotationType::POINT, AnnotationType::POSE}) {
        SCOPED_TRACE(type == AnnotationType::POINT ? "Point label" : "Pose label");
        write_file(root / "data.yaml", std::string("path: .\ntrain: images\nnames: [fish]\n")
                   + (type == AnnotationType::POINT ? "task: locate\nradii: {0: 5}\n" : "kpt_shape: [1, 3]\n"));
        for(const auto& [description, xy, can_import] : cases) {
            SCOPED_TRACE(::testing::Message() << description << " at " << xy);
            write_file(root / "labels" / "frame_000100.txt",
                       type == AnnotationType::POINT ? std::string("0 5 ") + xy + "\n"
                       : std::string("0 0.5 0.5 0.5 0.5 ") + xy + " 2\n");
            const auto preview = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);
            if(can_import) {
                ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
                const auto& annotation = preview.annotations.at(0_f).front();
                EXPECT_EQ(type, annotation.type);
                EXPECT_EQ(Annotation::Point_t(199, 99, true), annotation.points.front());
                EXPECT_NO_THROW(annotation_to_yolo({}, annotation, Size2(200, 100), {"tip"}, {}, 5.f));
            } else {
                EXPECT_FALSE(preview.can_import());
                EXPECT_TRUE(preview.annotations.empty());
            }
        }
    }
}

TEST(DetectAnnotationImporter, RejectsCocoPixelLocationsAtOuterImageBoundary) {
    auto root = make_temp_dataset("coco_pixel_boundary");
    struct Case {
        const char* description;
        const char* xy;
        bool can_import;
    };
    // COCO supplies pixel coordinates directly, including fractional positions.
    constexpr Case cases[] {
        {"Last valid pixel", "199,99", true},
        {"Right boundary", "200,99", false},
        {"Bottom boundary", "199,100", false},
        {"Rounds onto the right boundary", "199.9,99", false},
        {"Rounds onto the bottom boundary", "199,99.9", false}
    };
    for(auto type : {AnnotationType::POINT, AnnotationType::POSE}) {
        SCOPED_TRACE(type == AnnotationType::POINT ? "Point label" : "Pose label");
        for(const auto& [description, xy, can_import] : cases) {
            SCOPED_TRACE(::testing::Message() << description << " at " << xy);
            write_file(root / "_annotations.coco.json",
                       std::string(R"({"images":[{"id":1,"file_name":"frame_000100.jpg","width":200,"height":100}],"annotations":[{"id":1,"image_id":1,"category_id":0,)")
                       + (type == AnnotationType::POINT ? R"("trex_annotation_type":"point",)" : "")
                       + R"("keypoints":[)" + xy + R"(,2],"num_keypoints":1}],"categories":[{"id":0,"name":"fish","keypoints":["tip"]}]})");
            const auto preview = preview_coco_import(default_import_options(root / "_annotations.coco.json"));
            if(can_import) {
                ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
                const auto& annotation = preview.annotations.at(0_f).front();
                EXPECT_EQ(type, annotation.type);
                EXPECT_EQ(Annotation::Point_t(199, 99, true), annotation.points.front());
                EXPECT_NO_THROW(build_coco_json({}, preview.annotations, {0_f}, Size2(200, 100), {"tip"}, {}, 5.f));
            } else {
                EXPECT_FALSE(preview.can_import());
                EXPECT_TRUE(preview.annotations.empty());
            }
        }
    }
}

TEST(DetectAnnotationImporter, RoundTripsPoseVisibility) {
    const std::vector<std::string> names{"a", "b", "c", "d"};
    for(bool visible : {false, true}) {
        const Annotation::Point_t point{100, 50, visible};
        EXPECT_EQ(visible ? "[100,50,1]" : "[100,50,0]", point.toStr());
        const auto point_json = point.to_json();
        ASSERT_TRUE(point_json.is_array());
        ASSERT_EQ(3u, point_json.get_array().size());
        ASSERT_TRUE(point_json.get_array().at(2).is_number());
        EXPECT_EQ(visible ? 1 : 0, point_json.get_array().at(2).get_number());
        EXPECT_EQ(point, Annotation::Point_t::fromStr(visible ? "[100,50,1]" : "[100,50,0]"));
        EXPECT_EQ(point, Annotation::Point_t::fromStr(point.toStr()));
        EXPECT_EQ(Vec2(100, 50), Meta::fromStr<Vec2>(point.toStr()));

        AnnotationMap annotations;
        annotations[3_f] = {make_annotation(0, AnnotationType::POSE,
            {{100, 50, visible}, {300, 150, false}, {}, {0, 25, false}})};
        const auto& expected = annotations.at(3_f).front();
        EXPECT_EQ(expected.points, AnnotationMap::fromStr(annotations.toStr()).at(3_f).front().points);
        EXPECT_EQ(expected.points, AnnotationMap::fromStr(glz::write_json(annotations.to_json()).value()).at(3_f).front().points);

        const auto yolo = annotation_to_yolo({}, expected, Size2(400, 200), names);
        EXPECT_EQ(std::string("0 0.375 0.4375 0.75 0.625 0.25 0.25 ")
                  + (visible ? "2" : "1") + " 0.75 0.75 1 0 0 0 0 0.125 1", yolo);
        const auto coco = build_coco_json({}, annotations, {3_f}, Size2(400, 200), names);
        const auto& object = coco.get_object().at("annotations").get_array().front().get_object();
        const auto& points = object.at("keypoints").get_array();
        EXPECT_EQ(visible ? 2 : 1, points.at(2).get_number());
        EXPECT_EQ(1, points.at(5).get_number());
        EXPECT_EQ(0, points.at(8).get_number());
        EXPECT_EQ(1, points.at(11).get_number());
        EXPECT_EQ(3, object.at("num_keypoints").get_number());
        EXPECT_EQ(0, object.at("bbox").get_array().at(0).get_number());
        EXPECT_EQ(25, object.at("bbox").get_array().at(1).get_number());
        EXPECT_EQ(300, object.at("bbox").get_array().at(2).get_number());
        EXPECT_EQ(125, object.at("bbox").get_array().at(3).get_number());

        auto root = make_temp_dataset("pose_visibility");
        write_file(root / "data.yaml", "path: .\ntrain: images\nnames: [fish]\nkpt_shape: [4, 3]\n");
        write_file(root / "images" / "source_index_000003.jpg");
        write_file(root / "labels" / "source_index_000003.txt", yolo + "\n");
        write_file(root / "_annotations.coco.json", glz::write_json(coco).value());
        for(auto format : {annotation_dataset::format_t::yolo, annotation_dataset::format_t::coco}) {
            auto options = default_import_options(root / (format == annotation_dataset::format_t::yolo
                ? "data.yaml" : "_annotations.coco.json"));
            options.format = format;
            options.video_size = Size2(400, 200);
            options.source_start = 0_f;
            options.source_end = 10_f;
            const auto preview = format == annotation_dataset::format_t::yolo
                ? preview_yolo_import(options, import_scope_t::all_videos) : preview_coco_import(options);
            ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
            const auto& imported = preview.annotations.at(3_f).front();
            EXPECT_EQ(AnnotationType::POSE, imported.type);
            EXPECT_EQ(expected.points, imported.points);
        }

        annotations[3_f] = {make_annotation(0, AnnotationType::POINT, {{0, 0, visible}})};
        const auto point_coco = build_coco_json({}, annotations, {3_f}, Size2(400, 200), {}, {}, 20.f);
        EXPECT_EQ(visible ? 2 : 1, point_coco.get_object().at("annotations").get_array().front()
                  .get_object().at("keypoints").get_array().at(2).get_number());
        write_file(root / "_annotations.coco.json", glz::write_json(point_coco).value());
        auto options = default_import_options(root / "_annotations.coco.json");
        options.source_start = 0_f;
        options.source_end = 10_f;
        const auto preview = preview_coco_import(options);
        ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);
        EXPECT_EQ(AnnotationType::POINT, preview.annotations.at(3_f).front().type);
        EXPECT_EQ(annotations.at(3_f).front().points, preview.annotations.at(3_f).front().points);
    }
    EXPECT_EQ(Annotation::Point_t(100, 50, true), Annotation::Point_t::fromStr("[100,50]"));
    EXPECT_EQ(Annotation::Point_t{}, Annotation::Point_t::invalid());
}

TEST(DetectAnnotationImporter, MalformedRowDropsImageAtomicallyKeepingSourceAndFrameConsistent) {
    // A label file with a valid row followed by a malformed one must contribute
    // nothing: previously the valid row was kept in source_annotations while the
    // frame was dropped from annotations, desyncing the two views (and making the
    // all_videos vs current_video scopes disagree for the very same file).
    auto root = make_temp_dataset("malformed_atomic");
    write_file(root / "data.yaml", "path: .\ntrain: images\nnames:\n  0: fish\n");

    // a clean image -> imports fully (source index 100 -> annotation frame 0)
    write_file(root / "images" / "frame_000100.jpg");
    write_file(root / "labels" / "frame_000100.txt", "0 0.5 0.5 0.5 0.5\n");

    // a valid row followed by a malformed row in the same file -> whole image dropped
    write_file(root / "images" / "frame_000101.jpg");
    write_file(root / "labels" / "frame_000101.txt", "0 0.5 0.5 0.5 0.5\n0 0.5 nope 0.5 0.5\n");

    auto preview = preview_yolo_import(default_import_options(root / "data.yaml"), import_scope_t::all_videos);

    ASSERT_TRUE(preview.can_import()) << Meta::toStr(preview.errors);

    // the clean image is imported; the malformed image is absent from BOTH views
    EXPECT_TRUE(preview.annotations.contains(0_f));
    EXPECT_FALSE(preview.annotations.contains(1_f));

    size_t source_total = 0;
    for(const auto& [source, by_index] : preview.source_annotations)
        for(const auto& [index, anns] : by_index)
            source_total += anns.size();

    size_t frame_total = 0;
    for(const auto& [frame, anns] : preview.annotations)
        frame_total += anns.size();

    // consistency: the malformed image contributes 0 to both views. Before the
    // fix this was 2 (source) vs 1 (frame) because the partial row leaked.
    EXPECT_EQ(source_total, frame_total);
    EXPECT_EQ(1u, frame_total);

    bool reported = false;
    for(const auto& w : preview.warnings)
        if(w.find("frame_000101") != std::string::npos)
            reported = true;
    EXPECT_TRUE(reported) << Meta::toStr(preview.warnings);
}

TEST(DetectAnnotationExporter, CocoExportsAllDetectClassesEvenWhenAbsentFromDataset) {
    // When detect_classes is set it is authoritative: every configured class must
    // be exported as a category, even classes that never appear in the dataset,
    // so COCO/YOLO outputs stay consistent across datasets of the same type.
    GlobalSettings::write([&](Configuration& config) {
        ::default_config::get(config);
    });
    // make sure the detect_classes -> names map callback is registered before we set it
    (void)track::detect::yolo::names::get_map();
    SETTING(detect_classes) = cmn::blob::MaybeObjectClass_t{
        cmn::blob::ObjectClass_t{{0, "fish"}, {1, "shrimp"}, {2, "crab"}}
    };

    AnnotationMap annotations;
    annotations[1_f].push_back(make_annotation(0, AnnotationType::BOX, {{10, 20, true}, {50, 80, true}})); // only class 0 is used

    auto json = build_coco_json({}, annotations, {1_f}, Size2(100, 100), {});

    const auto& categories = json.get_object().at("categories").get_array();
    std::set<std::string> names;
    for(const auto& c : categories)
        names.insert(c.get_object().at("name").get_string());

    EXPECT_EQ(3u, names.size());
    EXPECT_TRUE(names.contains("fish"));
    EXPECT_TRUE(names.contains("shrimp"));
    EXPECT_TRUE(names.contains("crab"));

    // restore the inferred (empty detect_classes) behavior for any other tests
    SETTING(detect_classes) = cmn::blob::MaybeObjectClass_t{};
}

TEST(DetectAnnotationExporter, MetadataIncludesAnnotationOnlyClassIds) {
    auto restore = GlobalSettings::read([](const Configuration& config) {
        return GlobalSettings::snapshot(config);
    });
    GlobalSettings::write([](Configuration& config) { ::default_config::get(config); });
    (void)yolo::names::get_map();
    SETTING(detect_classes) = blob::MaybeObjectClass_t{blob::ObjectClass_t{{0, "fish"}}};

    auto root = make_temp_dataset("annotation_only_classes");
    auto image = root / "input.png";
    ASSERT_TRUE(cv::imwrite(image.str(), cv::Mat(100, 200, CV_8UC3, cv::Scalar(0, 0, 0))));
    Options options;
    options.source = file::PathArray::from_files({image});
    options.output_directory = root / "yolo";
    options.detect_format = ObjectDetectionFormat::boxes;
    options.background_percent = 0.f;
    options.annotations[0_f].push_back(make_annotation(3, AnnotationType::BOX, {{10, 20, true}, {50, 80, true}}));

    const auto summary = export_dataset(options);
    ASSERT_TRUE(summary.can_export()) << Meta::toStr(summary.errors);
    const auto yaml = fkyaml::node::deserialize((options.output_directory / "data.yaml").read_file());
    EXPECT_EQ(4, yaml["nc"].get_value<int>());
    ASSERT_EQ(4u, yaml["names"].as_map().size());
    EXPECT_EQ("fish", yaml["names"][0].get_value<std::string>());
    EXPECT_EQ("class_1", yaml["names"][1].get_value<std::string>());
    EXPECT_EQ("class_2", yaml["names"][2].get_value<std::string>());
    ASSERT_TRUE(yaml["names"].contains(3));
    EXPECT_EQ("class_3", yaml["names"][3].get_value<std::string>());

    const auto coco = build_coco_json({}, options.annotations, {0_f}, Size2(200, 100), {});
    std::map<int, std::string> categories;
    for(const auto& category : coco.get_object().at("categories").get_array()) {
        const auto& object = category.get_object();
        categories.emplace(int(object.at("id").get_number()), object.at("name").get_string());
    }
    EXPECT_EQ((std::map<int, std::string>{{0, "fish"}, {3, "class_3"}}), categories);
    EXPECT_EQ(3, coco.get_object().at("annotations").get_array().front().get_object().at("category_id").get_number());
}
