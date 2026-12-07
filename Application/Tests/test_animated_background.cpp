#include <commons.pc.h>
#include <gtest/gtest.h>
#include <file/DataLocation.h>
#include <file/PathArray.h>
#include <misc/GlobalSettings.h>
#include <ui/AnimatedBackground.h>
#include <pv.h>
#include <core/BlurryVideoLoop.h>
#include <core/default_config.h>

using namespace cmn;
using cmn::Image;
using cmn::gui::AnimatedBackground;

namespace {

void reset_global_settings() {
    cmn::GlobalSettings::write([](cmn::Configuration& config) {
        config.values["video_conversion_range"] = cmn::Range<long_t>(-1, -1);
        config.values["meta_source_path"] = file::PathArray{};
        config.values["output_dir"] = file::Path{};
        config.values["output_prefix"] = file::RelativePath{};
        config.values["gui_source_video_frame"] = cmn::Frame_t{0u};
        config.values["gui_show_video_background"] = true;

        // AnimatedBackground constructs a FramePreloader, whose cache also
        // initializes these two values even though it does not read them here.
        config.values["frame_rate"] = uint32_t{0};
        config.values["gui_playback_speed"] = 1.f;
    });
}

void register_data_locations_once() {
    static const bool registered = [] {
        default_config::register_default_locations();
        return true;
    }();
    (void)registered;
}

class AnimatedBackgroundTest : public ::testing::Test {
protected:
    void SetUp() override {
        reset_global_settings();
        register_data_locations_once();
    }

    static Image::Ptr make_image(uint32_t rows = 2,
                                 uint32_t cols = 2,
                                 uint8_t channels = 4)
    {
        return Image::Make(rows, cols, channels);
    }
};

TEST_F(AnimatedBackgroundTest, MalformedSourceSettingStillUsesThePvHeader) {
    const auto recording = file::Path("shoal.pv").absolute();
    const auto movie = file::DataLocation::parse("input", file::Path(TREX_TEST_FOLDER) / "../../videos/8guppies_20s.mp4");
    ASSERT_TRUE(movie.is_regular());
    auto video = pv::File::Write<pv::FileMode::WRITE>(recording, meta_encoding_t::gray);
    video.set_resolution(Size2(16, 16));
    video.set_source(movie.str());
    video.set_conversion_range({10u, 11u});
    SETTING(video_conversion_range) = Range<long_t>(3, 11);
    SETTING(source) = file::PathArray::from_file(recording);
    ASSERT_THROW(GlobalSettings::write([](Configuration& config) {
        config.values["meta_source_path"].get().set_value_from_string("PathArray<invalid>");
    }), std::exception);

    const auto result = AnimatedBackground::configure_video_source(&video);
    ASSERT_EQ(result.tests.size(), 1u);
    EXPECT_EQ(result.tests.front().first, file::PathArray::from_file(movie));
    EXPECT_EQ(result.tests.front().second, 10);
    EXPECT_TRUE(READ_SETTING(meta_source_path, file::PathArray).empty_or_invalid());
}

TEST_F(AnimatedBackgroundTest, ReplacingThePreviewCallbackDoesNotWaitForInference) {
    std::promise<void> processing, resume;
    auto started = processing.get_future();
    auto finished = resume.get_future().share();
    std::once_flag first_frame;

    BlurryVideoLoop loop("preview callback replacement");
    loop.set_path(file::PathArray::from_file(file::Path(TREX_TEST_FOLDER) / "../../videos/test.pv"));
    loop.set_processing_callback([&](Frame_t, cv::Mat&) {
        std::call_once(first_frame, [&] { processing.set_value(); });
        finished.wait();
    });
    loop.start();
    if(started.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
        resume.set_value();
        FAIL() << "The video worker did not reach the first frame.";
    }

    auto replaced = std::async(std::launch::async, [&] { loop.set_processing_callback({}); });
    EXPECT_EQ(replaced.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    resume.set_value();
    replaced.get();
}

static_assert(not std::is_copy_constructible_v<AnimatedBackground>);
static_assert(not std::is_move_constructible_v<AnimatedBackground>);

}
