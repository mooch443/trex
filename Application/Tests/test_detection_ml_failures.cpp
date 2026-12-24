#include <commons.pc.h>

#include "gtest/gtest.h"
#include <misc/CommandLine.h>
#include <misc/CropOffsets.h>
#include <misc/Path.h>

#include "segmenter_test_utils.h"

#include <core/SizeFilters.h>
#include <ml/ClosedLoop.h>
#include <ml/VisualIdentification.h>
#include <python/Detection.h>
#include <python/PipelineRegistry.h>
#include <python/PythonWrapper.h>
#include <python/YOLO.h>
#include <tracking/Tracker.h>
#include <ui/Categorize.h>
#include <ui/DetectionPreview.h>
#include <ui/Segmenter.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <optional>
#include <string_view>
#include <thread>

using namespace cmn;
using namespace cmn::file;
using namespace track;
using namespace track::detect;

namespace track::Categorize::Work {
void start_learning(std::weak_ptr<track::Tracker>, std::weak_ptr<pv::File>);
}

namespace {

namespace fs = std::filesystem;
using namespace trex_test;

constexpr auto kWaitDeadline = std::chrono::seconds(60);

class BinaryWatchdog {
    std::shared_ptr<std::atomic_bool> stopped = std::make_shared<std::atomic_bool>(false);

public:
    BinaryWatchdog() {
        std::thread([state = stopped]() {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(4);
            while(!state->load() && std::chrono::steady_clock::now() < deadline)
                std::this_thread::sleep_for(std::chrono::seconds(1));

            if(!state->load()) {
                fprintf(stderr, "[watchdog] ML failure tests exceeded their process deadline.\n");
                fflush(stderr);
                std::_Exit(2);
            }
        }).detach();
    }

    ~BinaryWatchdog() {
        stopped->store(true);
    }
};

BinaryWatchdog binary_watchdog;

void write_text_file(const fs::path& path, std::string_view contents) {
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    if(!stream)
        throw std::runtime_error("Cannot write test Python module: " + path.string());
    stream << contents;
    if(!stream)
        throw std::runtime_error("Failed while writing test Python module: " + path.string());
}

std::string indent_python(std::string_view body) {
    std::string result;
    size_t start = 0;
    while(start <= body.size()) {
        const auto end = body.find('\n', start);
        const auto line = body.substr(start, end == std::string_view::npos ? body.size() - start : end - start);
        result += "    ";
        result.append(line);
        result += '\n';
        if(end == std::string_view::npos)
            break;
        start = end + 1;
    }
    return result;
}

std::string bbx_module_source(std::string_view load_body, std::string_view predict_body) {
    std::string source = R"PY(import numpy as np
import TRex

def load_yolo(configs):
)PY";
    source += indent_python(load_body);
    source += R"PY(
def _empty_result(index):
    empty = np.empty((0,), dtype=np.float32)
    return TRex.Result(
        index,
        TRex.Boxes(empty),
        [],
        TRex.KeypointData(np.empty((0, 0, 3), dtype=np.float32)),
        TRex.ObbData(empty),
        TRex.PointData(empty),
    )

def _result_count(input):
    return len(input.images())

def predict(input):
)PY";
    source += indent_python(predict_body);
    return source;
}

class PythonMlEnvironment final : public ::testing::Environment {
public:
    fs::path original_directory;
    fs::path root;
    fs::path model;
    bool available{false};
    std::string unavailable_reason;

    void SetUp() override {
        try {
            original_directory = fs::current_path();
            root = fs::temp_directory_path() / ("trex-ml-failures-" + unique_suffix());
            fs::create_directories(root / "launch");
            fs::current_path(root / "launch");
            model = root / "dummy.pt";

            write_text_file(root / "trex_init.py", "import TRex\n");
            write_text_file(root / "trex_yolo.py", "# Module presence is required by the detector reload path.\n");
            write_text_file(root / "trex_detection_model.py", "# Module presence is required by the detector reload path.\n");
            fs::create_hard_link(
                root / "trex_detection_model.py",
                root / "trex_rfdetr.py");
            write_text_file(model, "test model placeholder\n");
            write_bbx("return configs", "return [_empty_result(i) for i in range(_result_count(input))]");

            GlobalSettings::write([](Configuration& config) {
                ::default_config::get(config);
            });
            char executable[] = "test_detection_ml_failures";
            char* argv[] = {executable, nullptr};
            CommandLine::init(1, argv, true);
            register_data_locations_once();
#ifdef TREX_TEST_PYTHON_PROBE_DIR
            SETTING(wd) = Path(TREX_TEST_PYTHON_PROBE_DIR);
#endif
            file::DataLocation::replace_path("app", [app = Path(root.string())](const Configuration&, Path path) {
                return path.is_absolute() ? path : app / path;
            });

            Python::configure_runtime(
                GlobalSettings::instance(),
                file::DataLocation::instance_or_throw(),
                Python::get_instance(),
                &testTileBuffers(),
                [](auto& name, auto& mat) { tf::imshow(name, mat); },
                []() { tf::destroyAllWindows(); }
            );
            Python::ensure_python_impl_loaded();
            buffers::TileBuffers::create();

            auto ready = Python::schedule([]() {});
            if(not cmn::is_future_ready<cmn::Milliseconds{kWaitDeadline}>(ready)) {
                unavailable_reason = "Embedded Python initialization timed out.";
                return;
            }
            ready.get();
            available = true;
        } catch(const std::exception& ex) {
            unavailable_reason = ex.what();
        }
    }

    void TearDown() override {
        if(available) {
            try {
                auto future = Python::deinit();
                if(future.valid())
                    future.get();
            } catch(const std::exception& ex) {
                ADD_FAILURE() << "Python::deinit() failed: " << ex.what();
            } catch(...) {
                ADD_FAILURE() << "Python::deinit() failed with an unknown exception.";
            }
            available = false;
        }

        std::error_code ec;
        fs::current_path(original_directory);
        fs::remove_all(root, ec);
    }

    void write_bbx(std::string_view load_body, std::string_view predict_body) const {
        write_text_file(root / "bbx_saved_model.py", bbx_module_source(load_body, predict_body));
    }
};

auto* python_environment = static_cast<PythonMlEnvironment*>(
    ::testing::AddGlobalTestEnvironment(new PythonMlEnvironment));

#if !COMMONS_NO_PYTHON
TEST(VisualIdentification, LoadedWeightsPreserveRectangularCropDimensions) {
    const vi::VIWeights weights{
        ._resolution = DetectResolution{24, 16}
    };
    const auto loaded = vi::VIWeights::fromStr(weights.toStr());
    ASSERT_TRUE(loaded.resolution());
    EXPECT_EQ(loaded.resolution()->width, 24);
    EXPECT_EQ(loaded.resolution()->height, 16);
}

TEST(VisualIdentification, ApplyKeepsItsCropSizeUntilTheLastBatchFinishes) {
    ASSERT_TRUE(python_environment->available) << python_environment->unavailable_reason;
    write_text_file(python_environment->root / "visual_recognition_torch.py", R"PY(
def refresh_settings(settings):
    return settings["width"] == 24 and settings["height"] == 16
)PY");
    Python::schedule([] { Python::check_module("visual_recognition_torch"); }).get();
    const auto previous = READ_SETTING(individual_image_size, Size2);
    SETTING(individual_image_size) = Size2(24, 16);
    const auto weights = std::make_shared<const vi::VIWeights>(vi::VIWeights{
        ._loaded = true,
        ._status = vi::VIWeights::FINISHED
    });
    Python::VINetwork::set_status({.weights = weights});
    {
        auto applying = Python::VINetwork::hold_image_size();
        SETTING(individual_image_size) = Size2(48, 32);
        Python::schedule([] {}).get();
        EXPECT_EQ(*applying, Size2(24, 16));
        EXPECT_EQ(Python::VINetwork::status().weights, weights);
    }
    Python::schedule([] {}).get();
    EXPECT_FALSE(Python::VINetwork::status().weights);
    SETTING(individual_image_size) = previous;
    Python::schedule([] { Python::unload_module("visual_recognition_torch"); }).get();
}

TEST(PythonModulePaths, ImportsFromAppAndPreservesTheLaunchDirectory) {
    ASSERT_TRUE(python_environment->available) << python_environment->unavailable_reason;
    const auto app = python_environment->root;
    const auto launch = app / "launch";
    EXPECT_TRUE(fs::equivalent(fs::current_path(), launch));

    write_text_file(app / "path_probe.py", R"PY(import os
import path_probe_sibling
directory_during_import = os.getcwd()
sibling_file = path_probe_sibling.__file__
)PY");
    write_text_file(app / "path_probe_sibling.py", "# bundled sibling\n");
    write_text_file(launch / "path_probe.py", "raise RuntimeError('loaded the launch-directory module')\n");
    write_text_file(launch / "path_probe_sibling.py", "raise RuntimeError('loaded the launch-directory sibling')\n");

    std::string module_file, sibling_file, directory_during_import;
    auto loaded = Python::schedule([&] {
        Python::check_module("path_probe");
        module_file = Python::get_variable<std::string>("__file__", "path_probe");
        sibling_file = Python::get_variable<std::string>("sibling_file", "path_probe");
        directory_during_import = Python::get_variable<std::string>("directory_during_import", "path_probe");
    });
    EXPECT_NO_THROW(loaded.get());
    EXPECT_TRUE(fs::equivalent(fs::current_path(), launch));
    ASSERT_FALSE(directory_during_import.empty());
    EXPECT_TRUE(fs::equivalent(directory_during_import, launch));
    EXPECT_EQ(fs::weakly_canonical(module_file), fs::canonical(app / "path_probe.py"));
    EXPECT_EQ(fs::weakly_canonical(sibling_file), fs::canonical(app / "path_probe_sibling.py"));
}

TEST(PythonModulePaths, EmbeddedPythonCannotChangeTheLaunchDirectory) {
    ASSERT_TRUE(python_environment->available) << python_environment->unavailable_reason;
    const auto launch = python_environment->root / "launch";
    auto checked = Python::schedule([] {
        Python::execute(R"PY(import os

launch = os.getcwd()
try:
    os.chdir(os.pardir)
except PermissionError:
    assert os.getcwd() == launch
else:
    os.chdir(launch)
    raise AssertionError("Embedded Python changed the process working directory.")
)PY");
    });
    EXPECT_NO_THROW(checked.get());
    EXPECT_TRUE(fs::equivalent(fs::current_path(), launch));
}

TEST(PythonModulePaths, ClosedLoopLoadsTheConfiguredScriptFromTheLaunchDirectory) {
    ASSERT_TRUE(python_environment->available) << python_environment->unavailable_reason;
    const auto app = python_environment->root;
    const auto scripts = app / "launch" / "custom scripts";
    fs::create_directories(scripts);
    write_text_file(app / "closed_loop_beta.py", "raise RuntimeError('loaded the bundled closed-loop script')\n");
    write_text_file(scripts / "closed_loop_beta.py", R"PY(from pathlib import Path
def init():
    Path(__file__).with_suffix(".loaded").touch()
def deinit():
    pass
)PY");

    const auto previous = READ_SETTING(closed_loop_path, file::Path);
    SETTING(closed_loop_path) = file::Path("custom scripts/closed_loop_beta.py");
    EXPECT_NO_THROW({ ml::ClosedLoop loop; });
    SETTING(closed_loop_path) = previous;
    EXPECT_TRUE(fs::is_regular_file(scripts / "closed_loop_beta.loaded"));
    EXPECT_TRUE(fs::equivalent(fs::current_path(), app / "launch"));
}

TEST(PythonModulePaths, BundledClosedLoopRunsFromTheLaunchDirectory) {
    ASSERT_TRUE(python_environment->available) << python_environment->unavailable_reason;
    const auto app = python_environment->root;
    const auto launch = app / "launch";
    write_text_file(app / "closed_loop_beta.py", R"PY(from pathlib import Path
assert __name__ == "closed_loop_beta"

def init():
    Path("closed_loop_started").touch()

def deinit():
    Path("closed_loop_stopped").touch()
)PY");

    const auto previous = READ_SETTING(closed_loop_path, file::Path);
    SETTING(closed_loop_path) = file::Path("closed_loop_beta.py");
    EXPECT_NO_THROW({ ml::ClosedLoop loop; });
    SETTING(closed_loop_path) = previous;

    EXPECT_TRUE(fs::is_regular_file(launch / "closed_loop_started"));
    EXPECT_TRUE(fs::is_regular_file(launch / "closed_loop_stopped"));
}

TEST(PythonModulePaths, CheckingChangedSourceWithoutAnUnloaderPreservesModuleState) {
    ASSERT_TRUE(python_environment->available) << python_environment->unavailable_reason;
    const auto script = python_environment->root / "training_state.py";
    write_text_file(script, "weights = 'initial'\n");

    auto checked = Python::schedule([&] {
        Python::check_module("training_state");
        Python::set_variable("weights", std::string("trained"), "training_state");
        write_text_file(script, "weights = 'replacement'\n");
        EXPECT_TRUE(Python::check_module("training_state"));
        EXPECT_EQ(Python::get_variable<std::string>("weights", "training_state"), "trained");
    });
    ASSERT_NO_THROW(checked.get());
}

TEST(PythonModulePaths, FailedScriptImportRestoresThePreviousModule) {
    ASSERT_TRUE(python_environment->available) << python_environment->unavailable_reason;
    const auto script = python_environment->root / "broken_script.py";
    write_text_file(script, "raise RuntimeError('script import failed')\n");
    const auto name = file::Path(script.string()).remove_extension().str();

    auto checked = Python::schedule([&] {
        Python::set_variable("script_name", name);
        Python::execute("import sys, types\n"
                        "previous_module = types.ModuleType(script_name)\n"
                        "sys.modules[script_name] = previous_module\n");
        EXPECT_THROW(Python::check_module(name), SoftExceptionImpl);
        EXPECT_FALSE(Python::has_loaded_module(name));
        Python::execute("assert sys.modules.pop(script_name, None) is previous_module");
    });
    ASSERT_NO_THROW(checked.get());
}
#endif

void configure_yolo_settings() {
    GlobalSettings::write([](Configuration& config) {
        ::default_config::get(config);
    });

    SETTING(wd) = Path(python_environment->root.string());
    SETTING(detect_type) = ObjectDetectionType_t{ObjectDetectionType::yolo};
    SETTING(detect_model) = Path(python_environment->model.string());
    SETTING(detect_batch_size) = uchar(1);
    SETTING(detect_resolution) = DetectResolution{32, 32};
    SETTING(detect_tile_image) = uchar(0);
    SETTING(detect_tile_target_width) = uint16_t(0);
    SETTING(detect_tile_overlap) = float(0);
    SETTING(track_background_subtraction) = false;
    SETTING(calculate_posture) = false;
    SETTING(meta_encoding) = meta_encoding_t::gray;
    SETTING(nowindow) = true;
    SETTING(auto_quit) = false;
    SETTING(terminate) = false;
    SETTING(error_terminate) = false;
}

std::optional<std::string> deinit_detection() {
    auto future = std::async(std::launch::async, []() -> std::optional<std::string> {
        try {
            Detection::deinit();
            return std::nullopt;
        } catch(const std::exception& ex) {
            return ex.what();
        }
    });

    if(not cmn::is_future_ready<cmn::Milliseconds{kWaitDeadline}>(future)) {
        ADD_FAILURE() << "Detection::deinit() did not finish before the deadline.";
        return "timeout";
    }
    return future.get();
}

TileImage make_tile(Frame_t frame_index, const std::shared_ptr<std::atomic_size_t>& callbacks) {
    TileImage tile;
    tile.tile_size = Size2(8, 8);
    tile.source_size = Size2(8, 8);
    tile.prepared_size = Size2(8, 8);
    tile.data.image = Image::Make(8, 8, 3);
    tile.data.image->set_index(frame_index.get());
    tile.images.push_back(YoloImage{
        Image::Make(8, 8, 3),
        frame_index.get(),
        TileGeometry{
            .source_region = SourceRect(0, 0, 8, 8),
            .tile_content = TileRect(0, 0, 8, 8),
            .tile_size = Size2(8, 8)
        }
    });
    tile.callback = [callbacks]() {
        callbacks->fetch_add(1);
    };
    return tile;
}

struct AppliedBatch {
    std::vector<std::future<SegmentationData>> futures;
    std::shared_ptr<std::atomic_size_t> callbacks = std::make_shared<std::atomic_size_t>(0);
};

AppliedBatch apply_tiles(size_t count, Frame_t first_frame = 0_f) {
    AppliedBatch batch;
    std::vector<TileImage> tiles;
    tiles.reserve(count);
    batch.futures.reserve(count);

    for(size_t i = 0; i < count; ++i) {
        auto tile = make_tile(first_frame + Frame_t(narrow_cast<long_t>(i)), batch.callbacks);
        tile.promise = std::make_unique<std::promise<SegmentationData>>();
        batch.futures.emplace_back(tile.promise->get_future());
        tiles.emplace_back(std::move(tile));
    }

    YOLO::apply(std::move(tiles));
    return batch;
}

void expect_soft_failures(AppliedBatch& batch, std::string_view expected_message = {}) {
    for(auto& future : batch.futures) {
        ASSERT_TRUE(cmn::is_future_ready<cmn::Milliseconds{kWaitDeadline}>(future))
            << "A YOLO result promise was never completed.";
        try {
            (void)future.get();
            ADD_FAILURE() << "Expected the YOLO result future to fail.";
        } catch(const SoftExceptionImpl& ex) {
            if(!expected_message.empty())
                EXPECT_NE(std::string(ex.what()).find(expected_message), std::string::npos) << ex.what();
        } catch(const std::future_error& ex) {
            ADD_FAILURE() << "Promise failed as broken_promise instead of SoftException: " << ex.what();
        } catch(const std::exception& ex) {
            ADD_FAILURE() << "Promise failed with the wrong exception type: " << ex.what();
        }
    }

    const auto deadline = std::chrono::steady_clock::now() + kWaitDeadline;
    while(batch.callbacks->load() != batch.futures.size()
          && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(10ms);
    }
    EXPECT_EQ(batch.callbacks->load(), batch.futures.size());
}

void expect_success(AppliedBatch& batch) {
    for(auto& future : batch.futures) {
        ASSERT_TRUE(cmn::is_future_ready<cmn::Milliseconds{kWaitDeadline}>(future));
        EXPECT_NO_THROW((void)future.get());
    }

    const auto deadline = std::chrono::steady_clock::now() + kWaitDeadline;
    while(batch.callbacks->load() != batch.futures.size()
          && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(10ms);
    }
    EXPECT_EQ(batch.callbacks->load(), batch.futures.size());
}

class MLFailures : public ::testing::Test {
protected:
    void SetUp() override {
        if(!python_environment->available)
            GTEST_SKIP() << python_environment->unavailable_reason;

        testTileBuffers().clear();
        buffers::TileBuffers::clear();
        configure_yolo_settings();
        python_environment->write_bbx(
            "return configs",
            "return [_empty_result(i) for i in range(_result_count(input))]");
    }

    void TearDown() override {
        if(python_environment->available
           && detect::try_pipeline_manager(ObjectDetectionType::yolo))
        {
            const auto error = deinit_detection();
            if(error)
                ADD_FAILURE() << "Detection::deinit() failed: " << *error;
        }

        testTileBuffers().clear();
        if(buffers::TileBuffers::instance_if_set())
            buffers::TileBuffers::clear();
    }
};

TEST_F(MLFailures, PreviewChangesTileSizeBetweenBackgroundSubtractionAndYolo) {
    const auto source = PathArray::from_input("webcam");
    DetectionPreview preview(source);
    preview.set_source(source);

    SETTING(reset_average) = true;
    SETTING(detect_type) = ObjectDetectionType_t{ObjectDetectionType::background_subtraction};
    cv::Mat background_frame(675, 1280, CV_8UC1, cv::Scalar(0));
    auto background = preview.preprocess(0_f, background_frame);
    ASSERT_TRUE(background);
    preview.colorize(*background, background_frame);
    ASSERT_EQ(background_frame.type(), CV_8UC4);

    // YOLO prepares a 1088 x 612 tile for this 16:9 frame. A successful
    // preview produces a color frame even when the test model finds no objects.
    SETTING(detect_resolution) = DetectResolution{1088, 1088};
    SETTING(detect_type) = ObjectDetectionType_t{ObjectDetectionType::yolo};
    cv::Mat model_frame(720, 1280, CV_8UC1, cv::Scalar(0));
    auto model = preview.preprocess(1_f, model_frame);
    ASSERT_TRUE(model);
    preview.colorize(*model, model_frame);
    EXPECT_EQ(model_frame.type(), CV_8UC4);

    // Changing the resolution of the same model also changes the size of its pooled tiles.
    SETTING(detect_resolution) = DetectResolution{640, 640};
    cv::Mat smaller_model_frame(720, 1280, CV_8UC1, cv::Scalar(0));
    auto smaller_model = preview.preprocess(2_f, smaller_model_frame);
    ASSERT_TRUE(smaller_model);
    preview.colorize(*smaller_model, smaller_model_frame);
    EXPECT_EQ(smaller_model_frame.type(), CV_8UC4);

    SETTING(detect_type) = ObjectDetectionType_t{ObjectDetectionType::background_subtraction};
    cv::Mat next_background_frame(675, 1280, CV_8UC1, cv::Scalar(0));
    auto next_background = preview.preprocess(3_f, next_background_frame);
    ASSERT_TRUE(next_background);
    preview.colorize(*next_background, next_background_frame);
    EXPECT_EQ(next_background_frame.type(), CV_8UC4);
}

TEST_F(MLFailures, SwitchingPreviewSourcesStartsAFreshYoloTracker) {
    SETTING(yolo_tracking_enabled) = true;
    python_environment->write_bbx(
        "global tracking_started\ntracking_started = False\nreturn configs",
        "global tracking_started\n"
        "assert not tracking_started, 'The tracker retained state from the previous source'\n"
        "tracking_started = True\n"
        "return [_empty_result(0)]");

    const auto webcam = PathArray::from_input("webcam");
    const auto basler = PathArray::from_input("basler");
    DetectionPreview first(webcam), second(basler);
    const cv::Mat frame(32, 32, CV_8UC3, cv::Scalar(0));
    first.set_source(webcam);
    ASSERT_TRUE(first.preprocess(0_f, frame));
    second.set_source(basler);
    EXPECT_TRUE(second.preprocess(0_f, frame));
}

TEST_F(MLFailures, ReopeningTheCameraUsesItsNewBackground) {
    const auto camera = PathArray::from_input("webcam");
    DetectionPreview preview(camera);
    preview.set_source(camera);
    SETTING(reset_average) = true;
    SETTING(detect_type) = ObjectDetectionType_t{ObjectDetectionType::background_subtraction};
    SETTING(enable_difference) = true;
    SETTING(detect_threshold) = 1;

    const cv::Mat bright(8, 8, CV_8UC1, cv::Scalar(200));
    auto first = preview.preprocess(0_f, bright);
    ASSERT_TRUE(first);
    EXPECT_TRUE(first->detections.frame.mask().empty());

    preview.set_source({});
    preview.set_source(camera);
    const cv::Mat dark(8, 8, CV_8UC1, cv::Scalar(10));
    auto reopened = preview.preprocess(0_f, dark);
    ASSERT_TRUE(reopened);
    EXPECT_TRUE(reopened->detections.frame.mask().empty());
}

TEST_F(MLFailures, PreviewKeepsEveryIsolatedPixelAsAnObject) {
    const auto source = PathArray::from_input("webcam");
    DetectionPreview preview(source);
    preview.set_source(source);

    SETTING(reset_average) = true;
    SETTING(detect_type) = ObjectDetectionType_t{ObjectDetectionType::background_subtraction};
    SETTING(enable_difference) = false;
    SETTING(detect_threshold) = 1;

    // An empty row and column between dots keep them separate under 8-connectivity.
    cv::Mat frame = cv::Mat::zeros(514, 514, CV_8UC1);
    for(int y = 0; y < frame.rows; y += 2) {
        for(int x = 0; x < frame.cols; x += 2)
            frame.at<uchar>(y, x) = 255;
    }

    auto result = preview.preprocess(0_f, frame);
    ASSERT_TRUE(result);
    auto json = preview.object_json(*result);
    ASSERT_EQ(json["objects"].get_array().size(), 257u * 257u);

    for(const auto& object : result->detections.frame.mask()) {
        ASSERT_EQ(object->size(), 1u);
        const auto& line = object->front();
        ASSERT_EQ(line.x0, line.x1);
        ASSERT_EQ(frame.at<uchar>(line.y, line.x0), 255);
    }

    preview.colorize(*result, frame);
    cv::Mat colored;
    cv::inRange(frame, cv::Scalar(225, 60, 60, 255), cv::Scalar(225, 60, 60, 255), colored);
    EXPECT_EQ(cv::countNonZero(colored), 257 * 257);
    EXPECT_EQ(colored.at<uchar>(512, 512), 255);
    EXPECT_EQ(colored.at<uchar>(511, 511), 0);
}

TEST_F(MLFailures, PreviewFiltersObjectsAndPaintsTheCropUsedForDetection) {
    const auto source = PathArray::from_input("webcam");
    DetectionPreview preview(source);
    preview.set_source(source);

    SETTING(reset_average) = true;
    SETTING(detect_type) = ObjectDetectionType_t{ObjectDetectionType::background_subtraction};
    SETTING(enable_difference) = false;
    SETTING(detect_threshold) = 1;
    SETTING(cm_per_pixel) = Float2_t(1);
    SETTING(detect_size_filter) = SizeFilters({Range<double>(2, 3)});
    SETTING(crop_offsets) = CropOffsets(0.25f, 0.25f, 0.f, 0.f);

    cv::Mat frame = cv::Mat::zeros(8, 12, CV_8UC1);
    frame.at<uchar>(2, 3) = 128; // isolated pixel at the crop origin
    frame.at<uchar>(4, 7) = 128;
    frame.at<uchar>(5, 8) = 128; // diagonally connected to the preceding pixel

    auto result = preview.preprocess(0_f, frame);
    ASSERT_TRUE(result);
    const auto& masks = result->detections.frame.mask();
    ASSERT_EQ(masks.size(), 1u);
    EXPECT_EQ(lines_dimensions(*masks.front()), cv::Rect(4, 2, 2, 2));

    SETTING(crop_offsets) = CropOffsets{};
    SETTING(detect_threshold) = 200;
    auto next = preview.preprocess(1_f, frame);
    ASSERT_TRUE(next);
    EXPECT_TRUE(next->detections.frame.mask().empty());

    preview.colorize(*result, frame);
    EXPECT_EQ(frame.at<cv::Vec4b>(2, 3), cv::Vec4b(128, 128, 128, 255));
    EXPECT_EQ(frame.at<cv::Vec4b>(4, 7), cv::Vec4b(225, 60, 60, 255));
    EXPECT_EQ(frame.at<cv::Vec4b>(5, 8), cv::Vec4b(225, 60, 60, 255));
}

TEST_F(MLFailures, LegacyKeypointArraysInferConfidenceFromCoordinates) {
    auto checked = Python::schedule([] {
        Python::execute(R"PY(import numpy as np
import TRex

pose = TRex.KeypointData(np.array([[[12., 15.], [0., 0.]]], dtype=np.float32))
located, missing = pose.at(0).bones
assert (located.x, located.y, located.conf) == (12., 15., 1.)
assert (missing.x, missing.y, missing.conf) == (0., 0., 0.)

assert TRex.KeypointData(np.empty((0, 1, 2), dtype=np.float32)).num_bones() == 0
assert TRex.KeypointData([]).num_bones() == 0
)PY");
    });
    ASSERT_NO_THROW(checked.get());
}

TEST_F(MLFailures, PythonPixelViewKeepsTheNativeBatchAlive) {
    python_environment->write_bbx("return configs", R"PY(import builtins
import weakref

first, second = input.images()
assert first.orig_id == 0
assert second.orig_id == 1

pixels = first.pixels
assert pixels.shape == (8, 8, 3)
assert not pixels.flags.writeable
assert np.shares_memory(pixels, first.pixels)

builtins._trex_tile_pixels = pixels
builtins._trex_tile_batch = weakref.ref(input)
return [_empty_result(first.orig_id), _empty_result(second.orig_id)])PY");
    ASSERT_NO_THROW(Detection::init());

    auto batch = apply_tiles(2, 42_f);
    expect_success(batch);
    const auto error = deinit_detection();
    ASSERT_FALSE(error.has_value()) << error.value_or("");

    auto checked = Python::schedule([] {
        Python::execute(R"PY(import builtins
assert builtins._trex_tile_batch() is not None
del builtins._trex_tile_pixels
assert builtins._trex_tile_batch() is None
del builtins._trex_tile_batch
)PY");
    });
    ASSERT_NO_THROW(checked.get());
}

TEST_F(MLFailures, CategoryLearningCanRetryAfterInitializationFailure) {
    write_text_file(python_environment->root / "trex_learn_category.py", R"PY(import builtins
def start():
    builtins._trex_category_start_attempts = getattr(builtins, '_trex_category_start_attempts', 0) + 1
    raise RuntimeError('category initialization failure')
)PY");
    SETTING(categories_ordered) = std::vector<std::string>{"test"};
    auto tracker = Tracker::Make(Image::Make(8, 8, 1), meta_encoding_t::gray, Float2_t(8));

    for(int attempt = 1; attempt <= 2; ++attempt) {
        Categorize::Work::start_learning(tracker, {});
        const auto deadline = std::chrono::steady_clock::now() + kWaitDeadline;
        while(Categorize::Work::learning()
              && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(10ms);
        }
        const bool still_learning = Categorize::Work::learning();
        Categorize::Work::learning() = false;
        ASSERT_FALSE(still_learning);
        EXPECT_FALSE(Categorize::Work::initialized());
        auto checked = Python::schedule([attempt]() {
            Python::execute("import builtins\nassert builtins._trex_category_start_attempts == "
                            + std::to_string(attempt));
        });
        ASSERT_TRUE(cmn::is_future_ready<cmn::Milliseconds{kWaitDeadline}>(checked));
        ASSERT_NO_THROW(checked.get());
    }
}

TEST_F(MLFailures, UnsupportedModelTaskPreservesConfiguredFormat) {
    SETTING(detect_format) = ObjectDetectionFormat::poses;
    python_environment->write_bbx(
        "raise RuntimeError('Unknown task semantic')",
        "return []");

    std::string message;
    try {
        Detection::init();
        FAIL() << "Detection::init() unexpectedly accepted a failing model loader.";
    } catch(const std::exception& ex) {
        message = ex.what();
    }

    EXPECT_NE(message.find("Unknown task semantic"), std::string::npos) << message;
    EXPECT_EQ(READ_SETTING(detect_format, ObjectDetectionFormat_t), ObjectDetectionFormat::poses);
    const auto error = deinit_detection();
    EXPECT_FALSE(error.has_value()) << (error ? *error : "");
}

TEST_F(MLFailures, YoloModelInspectionPreservesConfiguredMetadata) {
    SETTING(detect_format) = ObjectDetectionFormat::poses;
    SETTING(detect_skeleton) = std::optional<blob::Pose::Skeletons>{
        blob::Pose::Skeletons{
            ._skeletons = {{"animal", blob::Pose::Skeleton{{{0, 1, ""}}}}}
        }
    };
    SETTING(detect_keypoint_format) = KeypointFormat{.n_points = 2, .n_dims = 2};
    SETTING(detect_keypoint_names) = KeypointNames{
        .names = std::map<size_t, std::string>{{0, "head"}, {1, "tail"}}
    };
    SETTING(region_model) = Path(python_environment->model.string());
    SETTING(region_resolution) = DetectResolution{24, 24};

    const std::vector<std::string> keys{
        "detect_classes", "detect_format", "detect_skeleton",
        "detect_keypoint_format", "detect_keypoint_names",
        "detect_requires_exact_input_size", "detect_resolution", "region_resolution"
    };
    const auto before = GlobalSettings::read([](const Configuration& config) {
        return config.values;
    });
    std::atomic_size_t changes{0};
    auto callback = GlobalSettings::register_callbacks<sprite::RegisterInit::DONT_TRIGGER>(
        keys, [&](auto) { ++changes; });

    for(const bool fail : {false, true}) {
        SCOPED_TRACE(fail ? "failed inspection" : "successful inspection");
        python_environment->write_bbx(
            fail ? "raise RuntimeError('inspection failed')" :
                "for config in configs:\n"
                "    config.output_format = TRex.ObjectDetectionFormat.boxes\n"
                "    config.trained_resolution = TRex.DetectResolution(64, 64)\n"
                "    config.requires_exact_input_size = True\n"
                "return configs",
            "return []");

        if(fail) {
            EXPECT_THROW(YOLO::init(), std::exception);
        } else {
            std::vector<ModelConfig> models;
            EXPECT_NO_THROW(models = YOLO::init());
            EXPECT_EQ(models.size(), 2u);
            for(const auto& config : models) {
                EXPECT_EQ(config.output_format, ObjectDetectionFormat::boxes);
                EXPECT_EQ(config.trained_resolution, (DetectResolution{64, 64}));
                EXPECT_TRUE(config.requires_exact_input_size);
            }
            EXPECT_NO_THROW(EXPECT_EQ(YOLO::init().size(), models.size()));
        }
        const auto error = deinit_detection();
        EXPECT_FALSE(error.has_value()) << (error ? *error : "");

        for(const auto& key : keys) {
            SCOPED_TRACE(key);
            EXPECT_EQ(GlobalSettings::get(key).get().valueString(),
                      before.at(key).get().valueString());
        }
    }
    GlobalSettings::unregister_callbacks(std::move(callback));
    EXPECT_EQ(changes.load(), 0u);
}

TEST_F(MLFailures, YoloDefaultModelDoesNotChangeConfiguredPath) {
    SETTING(detect_model) = Path{};
    const auto models = YOLO::init();
    ASSERT_EQ(models.size(), 1u);
    EXPECT_EQ(models.front().model_path, "yolo26n-pose.pt");
    EXPECT_TRUE(READ_SETTING(detect_model, Path).empty());
}

TEST_F(MLFailures, ProbeCleanupReleasesPythonModelsBeforeTheNextLoad) {
    for(const bool fail : {false, true}) {
        SCOPED_TRACE(fail ? "failed probe" : "successful probe");
        std::string load_body =
            "import builtins, weakref\n"
            "import trex_yolo, trex_rfdetr, trex_detection_model\n"
            "class ProbeModel:\n"
            "    def __init__(self):\n"
            "        self.cycle = self\n"
            "global model\n"
            "model = ProbeModel()\n"
            "builtins._trex_probe_ref = weakref.ref(model)\n"
            "builtins._trex_probe_numpy = np\n";
        load_body += fail ? "raise RuntimeError('probe failed')" : "return configs";
        python_environment->write_bbx(load_body, "return []");

        if(fail) {
            EXPECT_THROW(YOLO::init(), std::exception);
        } else {
            ASSERT_NO_THROW(YOLO::init());
        }
        ASSERT_NO_THROW(Python::schedule([]() {
            Python::execute(
                "import builtins\n"
                "assert builtins._trex_probe_ref() is not None\n");
        }).get());

        const auto error = deinit_detection();
        ASSERT_FALSE(error.has_value()) << (error ? *error : "");
        EXPECT_EQ(detect::try_pipeline_manager(ObjectDetectionType::yolo), nullptr);
        ASSERT_NO_THROW(Python::schedule([]() {
            Python::execute(
                "import builtins, sys\n"
                "assert set(('bbx_saved_model', 'trex_yolo', 'trex_rfdetr', "
                "'trex_detection_model')).isdisjoint(sys.modules)\n"
                "assert builtins._trex_probe_ref() is None\n"
                "assert sys.modules['numpy'] is builtins._trex_probe_numpy\n"
                "del builtins._trex_probe_ref, builtins._trex_probe_numpy\n");
            EXPECT_FALSE(Python::has_loaded_module("bbx_saved_model"));
        }).get());
    }

    python_environment->write_bbx(
        "return configs",
        "return [_empty_result(i) for i in range(_result_count(input))]");
    ASSERT_NO_THROW(Detection::init());
    auto batch = apply_tiles(1);
    expect_success(batch);
}

TEST_F(MLFailures, RectangularBufferMatchesIntegerVideoCrop) {
    SETTING(meta_video_size) = Size2(1920, 1080);
    SETTING(meta_video_scale) = 1.f;
    SETTING(crop_offsets) = CropOffsets(0.f, 0.0105f, 0.f, 0.f);
    ModelConfig model(ModelTaskType::detect, false, python_environment->model.string(), DetectResolution{576, 576});
    model.resize_step = 32;

    // The 1068.66px crop becomes a 1068px OpenCV ROI before detector resizing.
    EXPECT_EQ(get_model_image_size(&model), Size2(576, 320));
    EXPECT_EQ(get_model_image_size(&model, Size2(1920, 1068)), Size2(576, 320));
}

TEST_F(MLFailures, RectangularModelUsesSquareTilesWithLegacyMultiplier) {
    SETTING(detect_tile_image) = uchar(2);
    SETTING(meta_video_size) = Size2(720, 1280);
    python_environment->write_bbx(
        "configs[0].trained_resolution = TRex.DetectResolution(576, 576)\n"
        "configs[0].resize_step = 32\n"
        "return configs", "return []");

    const Detection detector;
    ASSERT_TRUE(detector.model);
    EXPECT_EQ(get_model_image_size(), Size2(576, 576));
    sprite::Map metadata;
    ::default_config::generate_delta_config(AccessLevelType::LOAD).write_to(metadata);
    EXPECT_EQ(metadata.at("detect_resolution").value<DetectResolution>(), (DetectResolution{576, 576}));
    EXPECT_TRUE(metadata.at("detect_requires_exact_input_size").value<bool>());
    EXPECT_EQ(READ_SETTING(detect_tile_target_width, uint16_t), 0);
}

TEST_F(MLFailures, ConversionAppliesModelMetadataAndPreservesConfiguredAnnotations) {
    const blob::MaybeObjectClass_t classes{blob::ObjectClass_t{{0, "animal"}}};
    const std::optional<blob::Pose::Skeletons> skeleton{
        blob::Pose::Skeletons{
            ._skeletons = {{"animal", blob::Pose::Skeleton{{{0, 1, ""}}}}}
        }
    };
    const KeypointNames names{.names = std::map<size_t, std::string>{{0, "head"}, {1, "tail"}}};
    SETTING(detect_classes) = classes;
    SETTING(detect_skeleton) = skeleton;
    SETTING(detect_keypoint_names) = names;

    for(const bool poses : {true, false}) {
        SCOPED_TRACE(poses ? "pose model with region model" : "box model without region model");
        SETTING(region_model) = poses ? Path(python_environment->model.string()) : Path{};
        python_environment->write_bbx(
            poses ?
                "for config in configs:\n"
                "    config.classes = {0: 'pose-animal'}\n"
                "    assert config.classes == {0: 'pose-animal'}\n"
                "    config.output_format = TRex.ObjectDetectionFormat.poses\n"
                "    config.trained_resolution = TRex.DetectResolution(64, 64)\n"
                "    config.keypoint_format = TRex.KeypointFormat(2, 3)\n"
                "    config.requires_exact_input_size = True\n"
                "return configs" :
                "for config in configs:\n"
                "    config.classes = {0: 'box-animal'}\n"
                "    assert config.classes == {0: 'box-animal'}\n"
                "    config.output_format = TRex.ObjectDetectionFormat.boxes\n"
                "    config.trained_resolution = TRex.DetectResolution(96, 96)\n"
                "    config.resize_step = 32\n"
                "return configs",
            "return []");

        const Detection detector;
        ASSERT_TRUE(detector.model);
        EXPECT_EQ(detector.model->resize_step, poses ? 0 : 32);
        EXPECT_EQ(get_model_image_size(&*detector.model, Size2(160, 90)),
                  poses ? Size2(64, 64) : Size2(96, 64));
        EXPECT_EQ(READ_SETTING(detect_format, ObjectDetectionFormat_t),
                  poses ? ObjectDetectionFormat::poses : ObjectDetectionFormat::boxes);
        EXPECT_EQ(READ_SETTING(detect_resolution, DetectResolution),
                  poses ? (DetectResolution{64, 64}) : (DetectResolution{96, 96}));
        EXPECT_EQ(READ_SETTING(region_resolution, DetectResolution),
                  poses ? (DetectResolution{64, 64}) : DetectResolution{});
        EXPECT_EQ(READ_SETTING(detect_requires_exact_input_size, bool), poses);
        EXPECT_EQ(READ_SETTING(detect_keypoint_format, KeypointFormat),
                  poses ? (KeypointFormat{.n_points = 2, .n_dims = 3}) : KeypointFormat{});
        EXPECT_EQ(READ_SETTING(detect_classes, blob::MaybeObjectClass_t),
                  (blob::MaybeObjectClass_t{blob::ObjectClass_t{{0, poses ? "pose-animal" : "box-animal"}}}));
        EXPECT_EQ(READ_SETTING(detect_skeleton, std::optional<blob::Pose::Skeletons>), skeleton);
        EXPECT_EQ(READ_SETTING(detect_keypoint_names, KeypointNames), names);

        const auto error = deinit_detection();
        ASSERT_FALSE(error.has_value()) << (error ? *error : "");
    }
}

TEST_F(MLFailures, ModuleImportFailureSurfacesAtPredict) {
    ASSERT_NO_THROW(Detection::init());

    // Reload failures leave the module unavailable; prediction must complete
    // every outstanding request with an error instead of dropping promises.
    write_text_file(
        python_environment->root / "bbx_saved_model.py",
        "raise RuntimeError('bbx module import exploded')\n");

    auto batch = apply_tiles(3);
    expect_soft_failures(batch);
}

TEST_F(MLFailures, ShortResultsResolveAllPromises) {
    python_environment->write_bbx("return configs", "return [_empty_result(0)]");
    ASSERT_NO_THROW(Detection::init());

    auto short_batch = apply_tiles(3);
    expect_soft_failures(short_batch, "returned 1 result");

    auto next_batch = apply_tiles(1);
    expect_success(next_batch);
}

TEST_F(MLFailures, PredictReturnsGarbageResolvesAllPromises) {
    python_environment->write_bbx("return configs", "return 42");
    ASSERT_NO_THROW(Detection::init());

    auto garbage_batch = apply_tiles(3);
    expect_soft_failures(garbage_batch);

    python_environment->write_bbx(
        "return configs",
        "return [_empty_result(i) for i in range(_result_count(input))]");
    auto next_batch = apply_tiles(1);
    expect_success(next_batch);
}

TEST_F(MLFailures, PredictRaisesAfterNFramesFullConversion) {
    python_environment->write_bbx(
        "global calls\ncalls = 0\nreturn configs",
        "global calls\ncalls += 1\nif calls > 2:\n    raise RuntimeError('CUDA out of memory during predict')\nreturn [_empty_result(i) for i in range(_result_count(input))]");

    const TempWorkspace ws = make_workspace();
    const auto source_paths = create_synthetic_sequence(ws.root / "source", 12);
    SETTING(output_dir) = Path((ws.root / "output").string());
    SETTING(filename) = file::Filename("synthetic_ml_failure");
    SETTING(source) = PathArray::from_files(source_paths);
    SETTING(save_raw_movie) = false;
    SETTING(frame_rate) = uint32_t(25);
    SETTING(track_threshold) = int(15);
    SETTING(meta_real_width) = Float2_t(1);
    SETTING(cm_per_pixel) = Float2_t(1);
    SETTING(average_samples) = uint32_t(4);
    SETTING(video_conversion_range) = Range<long_t>(-1, -1);

    auto completion = make_completion_state();
    auto result = completion->result.get_future();

    {
        Segmenter segmenter(
            [completion]() { signal_completion(completion, "eof"); },
            [completion](std::string error) {
                signal_completion(completion, "error:" + error);
            });

        ASSERT_NO_THROW(segmenter.open_video());
        ASSERT_NO_THROW(segmenter.start());
        ASSERT_TRUE(cmn::is_future_ready<cmn::Milliseconds{kWaitDeadline}>(result))
            << "Segmenter did not surface the Python prediction failure.";
    }

    const auto status = result.get();
    ASSERT_TRUE(status.starts_with("error:")) << status;
    EXPECT_NE(status.find("CUDA out of memory during predict"), std::string::npos) << status;
}

} // namespace
