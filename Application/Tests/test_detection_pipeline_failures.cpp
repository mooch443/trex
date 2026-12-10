#include <commons.pc.h>

#include "gtest/gtest.h"
#include <misc/Path.h>

#include "segmenter_test_utils.h"

#include <ui/Segmenter.h>
#include <ui/WorkProgress.h>
#include <python/PipelineRegistry.h>
#include <python/PrecomuptedDetection.h>
#include <processing/Background.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

using namespace cmn;
using namespace cmn::file;
using namespace track;
using namespace track::detect;

namespace {

namespace fs = std::filesystem;
using namespace trex_test;

/// Upper bound for any single blocking wait in these tests. A wedged
/// pipeline must fail the test, not stall CI until the ctest TIMEOUT.
constexpr auto kWaitDeadline = std::chrono::seconds(60);

/// Terminates the whole binary if a test overruns even its failed-wait
/// asserts (e.g. a destructor blocking forever after the wait timed out).
struct TestWatchdog {
    std::mutex mutex;
    std::condition_variable cv;
    bool stopped{false};
    std::thread thread;

    explicit TestWatchdog(std::chrono::seconds deadline)
        : thread([this, deadline]() {
            std::unique_lock guard(mutex);
            if (!cv.wait_for(guard, deadline, [this]() { return stopped; })) {
                fprintf(stderr, "[watchdog] Test exceeded its hard deadline - terminating binary.\n");
                fflush(stderr);
                std::_Exit(2);
            }
        })
    { }

    ~TestWatchdog() {
        {
            std::unique_lock guard(mutex);
            stopped = true;
        }
        cv.notify_all();
        thread.join();
    }
};

enum class FaultMode {
    succeed,             //!< behave like NoDetection::apply
    fail_with_exception, //!< set a SoftException on every promise (a raised CUDA OOM looks like this)
    drop_promises,       //!< destroy the promises unfulfilled -> broken_promise at the consumer
    throw_from_callback  //!< throw out of the pipeline callback without touching the promises
};

std::atomic<FaultMode> g_fault_mode{FaultMode::succeed};
std::atomic<size_t> g_succeed_first_n{0};
std::atomic<size_t> g_processed{0};

void invoke_tile_callback(TileImage& tile) {
    try {
        if (tile.callback)
            tile.callback();
    } catch (...) {
        FormatExcept("Exception in fake-pipeline tile callback.");
    }
}

void fulfill_like_no_detection(TileImage& tile) {
    SegmentationData data = std::move(tile.data);
    data.frame.set_encoding(Background::meta_encoding());

    if (tile.promise) {
        tile.promise->set_value(std::move(data));
        tile.promise = nullptr;
    }

    invoke_tile_callback(tile);
    tile.images.clear();
}

/// Replacement for the registered detection pipeline: succeeds for the
/// first `g_succeed_first_n` tiles, then misbehaves per `g_fault_mode`.
void fake_pipeline(std::vector<TileImage>&& tiled) {
    for (auto&& tile : tiled) {
        const auto index = g_processed.fetch_add(1);
        const auto mode = index < g_succeed_first_n.load()
            ? FaultMode::succeed
            : g_fault_mode.load();

        switch (mode) {
        case FaultMode::succeed:
            fulfill_like_no_detection(tile);
            break;

        case FaultMode::fail_with_exception:
            if (tile.promise) {
                try {
                    throw SoftException("CUDA out of memory (fake)");
                } catch (...) {
                    tile.promise->set_exception(std::current_exception());
                }
                tile.promise = nullptr;
            }
            invoke_tile_callback(tile);
            tile.images.clear();
            break;

        case FaultMode::drop_promises:
            // destroys the promise without fulfilling it
            tile.promise = nullptr;
            invoke_tile_callback(tile);
            tile.images.clear();
            break;

        case FaultMode::throw_from_callback:
            // the remaining tiles (incl. this one) die with the packet
            throw SoftException("fake pipeline callback exploded");
        }
    }
}

void set_fault_mode(FaultMode mode, size_t succeed_first_n = 0) {
    g_processed = 0;
    g_succeed_first_n = succeed_first_n;
    g_fault_mode = mode;
}

void configure_conversion_settings(const TempWorkspace& ws, const std::vector<cmn::file::Path>& source_paths) {
    const auto output_dir = ws.root / "output";

    SETTING(output_dir) = Path(output_dir.string());
    SETTING(filename) = file::Filename("synthetic_segment");
    SETTING(source) = PathArray::from_files(source_paths);
    SETTING(detect_type) = ObjectDetectionType_t{ObjectDetectionType::none};
    SETTING(track_background_subtraction) = false;
    SETTING(calculate_posture) = false;
    SETTING(meta_encoding) = meta_encoding_t::gray;
    SETTING(nowindow) = true;
    SETTING(auto_quit) = false;
    SETTING(save_raw_movie) = false;
    SETTING(frame_rate) = uint32_t(25);
    SETTING(track_threshold) = int(15);
    SETTING(meta_real_width) = Float2_t(1);
    SETTING(cm_per_pixel) = Float2_t(1);
    SETTING(average_samples) = uint32_t(4);
    SETTING(video_conversion_range) = Range<long_t>(-1, -1);
}

/// Runs a headless conversion over `frame_count` synthetic frames with the
/// fault-injecting pipeline and returns the completion status ("eof" or
/// "error:<message>"). Callbacks are wired like the headless
/// `start_converting()` in main.cpp when `set_terminate_flags` is true.
std::string run_conversion(size_t frame_count, bool set_terminate_flags = false) {
    register_data_locations_once();
    reset_global_settings();

    const TempWorkspace ws = make_workspace();
    const auto source_paths = create_synthetic_sequence(ws.root / "source", frame_count);
    configure_conversion_settings(ws, source_paths);

    SETTING(terminate) = false;
    SETTING(error_terminate) = false;

    auto completion = make_completion_state();
    auto future = completion->result.get_future();

    {
        Segmenter segmenter(
            [completion, set_terminate_flags]() {
                if (set_terminate_flags)
                    SETTING(terminate) = true;
                signal_completion(completion, "eof");
            },
            [completion, set_terminate_flags](std::string error) {
                if (set_terminate_flags) {
                    SETTING(error_terminate) = true;
                    SETTING(terminate) = true;
                }
                signal_completion(completion, "error:" + error);
            }
        );

        segmenter.open_video();

        /// open_video registered the real `none` pipeline via Detection{};
        /// replace it with the fault-injecting one. Batch size 1 keeps the
        /// per-tile fault sequence deterministic.
        detect::register_pipeline(
            ObjectDetectionType::none,
            1,
            /*start_paused=*/false,
            [](std::vector<TileImage>&& tiled) {
                fake_pipeline(std::move(tiled));
            });

        segmenter.start();

        if (not cmn::is_future_ready<cmn::Milliseconds{kWaitDeadline}>(future)) {
            ADD_FAILURE() << "Timed out waiting for the conversion to finish or fail.";
            return "timeout";
        }
    }

    detect::unregister_pipeline(ObjectDetectionType::none);
    return future.get();
}

} // namespace

TEST(PrecomputedBackground, BinaryPlaceholderUnpausesThePipeline) {
    TestWatchdog watchdog(kWaitDeadline);
    reset_global_settings();
    SETTING(meta_encoding) = meta_encoding_t::binary;
    detect::register_pipeline(ObjectDetectionType::precomputed, 1, true,
        [](std::vector<TileImage>&& tiled) {
            for(auto& tile : tiled)
                tile.images.clear();
        });

    auto background = Image::Make(48, 64, 1);
    background->set_to(0u);
    EXPECT_NO_THROW(PrecomputedDetection::set_background(std::move(background), meta_encoding_t::binary));

    auto& pipeline = detect::pipeline_manager(ObjectDetectionType::precomputed);
    auto enqueued = std::async(std::launch::async, [&pipeline]() {
        TileImage tile;
        tile.images.push_back(YoloImage{
            Image::Make(1, 1, 3),
            0u,
            TileGeometry{
                .source_region = SourceRect(0, 0, 1, 1),
                .tile_content = TileRect(0, 0, 1, 1),
                .tile_size = Size2(1, 1)
            }
        });
        pipeline.enqueue(std::move(tile));
    });
    EXPECT_TRUE(cmn::is_future_ready<cmn::Milliseconds{std::chrono::seconds(5)}>(enqueued));
    pipeline.set_paused(false);
    enqueued.get();
    pipeline.clean_up();
    PrecomputedDetection::set_background(nullptr, meta_encoding_t::binary);
    PrecomputedDetection::deinit();
}

TEST(PipelineFaults, SucceedingPipelineReachesEof) {
    TestWatchdog watchdog(kWaitDeadline * 3);
    set_fault_mode(FaultMode::succeed);

    const auto status = run_conversion(12);
    EXPECT_EQ(status, "eof") << status;
}

TEST(PipelineFaults, ClosedInputRejectsNewFramesWithoutThrowing) {
    reset_global_settings();
    PipelineManager<TileImage> pipeline(1, false, [](std::vector<TileImage>&&) {
        ADD_FAILURE() << "A frame submitted after Stop reached the detector.";
    });
    pipeline.close_input();

    TileImage tile;
    tile.images.push_back(YoloImage{
        Image::Make(1, 1, 3),
        0u,
        TileGeometry{
            .source_region = SourceRect(0, 0, 1, 1),
            .tile_content = TileRect(0, 0, 1, 1),
            .tile_size = Size2(1, 1)
        }
    });
    auto result = std::move(tile).enqueue(pipeline);
    EXPECT_FALSE(result.valid());
    EXPECT_EQ(tile.promise, nullptr);
    pipeline.clean_up();
}

TEST(PipelineFaults, StopDuringPredictionSavesTheActiveFrameWithoutStartingAnother) {
    TestWatchdog watchdog(kWaitDeadline * 3);
    register_data_locations_once();
    reset_global_settings();
    const auto ws = make_workspace();
    configure_conversion_settings(ws, create_synthetic_sequence(ws.root / "source", 12));

    std::promise<void> prediction_started, release_prediction;
    auto started = prediction_started.get_future();
    auto release = release_prediction.get_future();
    std::atomic<size_t> predictions{0};
    auto completion = make_completion_state();
    auto finished = completion->result.get_future();
    Path output;
    {
        Segmenter segmenter([&] { signal_completion(completion, "eof"); },
                            [&](std::string error) { signal_completion(completion, error); });
        segmenter.open_video();
        output = segmenter.output_file_path();
        detect::register_pipeline(ObjectDetectionType::none, 1, false, [&](std::vector<TileImage>&& tiles) {
            for(auto& tile : tiles) {
                if(predictions.fetch_add(1) == 0) {
                    prediction_started.set_value();
                    release.wait();
                }
                fulfill_like_no_detection(tile);
            }
        });
        segmenter.start();
        EXPECT_EQ(started.wait_for(kWaitDeadline), std::future_status::ready);
        segmenter.force_stop();
        EXPECT_EQ(finished.wait_for(std::chrono::seconds(0)), std::future_status::timeout);
        release_prediction.set_value();
        ASSERT_EQ(finished.wait_for(kWaitDeadline), std::future_status::ready);
        EXPECT_EQ(finished.get(), "eof");
    }
    EXPECT_EQ(predictions.load(), 1u);
    EXPECT_EQ(pv::File::Read(output).length(), 1_f);
}

TEST(PipelineFaults, StopDuringPredictionReportsTheDetectorFailure) {
    TestWatchdog watchdog(kWaitDeadline * 3);
    register_data_locations_once();
    reset_global_settings();
    const auto ws = make_workspace();
    configure_conversion_settings(ws, create_synthetic_sequence(ws.root / "source", 12));

    std::promise<void> prediction_started, release_prediction;
    auto started = prediction_started.get_future();
    auto release = release_prediction.get_future();
    auto completion = make_completion_state();
    auto finished = completion->result.get_future();
    std::atomic<bool> reached_eof{false};
    {
        Segmenter segmenter([&] {
            reached_eof = true;
            signal_completion(completion, "eof");
        }, [&](std::string error) {
            signal_completion(completion, "error:" + error);
        });
        segmenter.open_video();
        detect::register_pipeline(ObjectDetectionType::none, 1, false, [&](std::vector<TileImage>&& tiles) {
            prediction_started.set_value();
            release.wait();
            fulfill_like_no_detection(tiles.front());
            throw std::runtime_error("Detector failed while finishing the batch\n" + std::string(500, 'x') + "\nCUDA out of memory");
        });
        segmenter.start();
        EXPECT_EQ(started.wait_for(kWaitDeadline), std::future_status::ready);
        segmenter.force_stop();
        release_prediction.set_value();
        ASSERT_EQ(finished.wait_for(kWaitDeadline), std::future_status::ready);
        const auto status = finished.get();
        EXPECT_TRUE(status.starts_with("error:")) << status;
        EXPECT_NE(status.find("Detector failed while finishing the batch"), std::string::npos) << status;
        EXPECT_NE(status.find("[...]"), std::string::npos) << status;
        EXPECT_TRUE(status.ends_with("CUDA out of memory")) << status;
    }
    EXPECT_FALSE(reached_eof);
}

TEST(PipelineFaults, PredictFailsMidConversionStopsWithError) {
    TestWatchdog watchdog(kWaitDeadline * 3);
    set_fault_mode(FaultMode::fail_with_exception, 4);

    const auto status = run_conversion(12);
    ASSERT_TRUE(status.starts_with("error:")) << status;
    EXPECT_NE(status.find("CUDA out of memory (fake)"), std::string::npos) << status;
}

TEST(PipelineFaults, CallbackDropsPromisesStillTerminates) {
    TestWatchdog watchdog(kWaitDeadline * 3);
    set_fault_mode(FaultMode::drop_promises);

    /// a dropped promise surfaces as std::future_error (broken_promise) at
    /// the consumer; the conversion must end with an error, never hang.
    const auto status = run_conversion(12);
    ASSERT_TRUE(status.starts_with("error:")) << status;
}

TEST(PipelineFaults, CallbackThrowsStillTerminates) {
    TestWatchdog watchdog(kWaitDeadline * 3);
    set_fault_mode(FaultMode::throw_from_callback);

    /// the exception is parked in the pipeline's async future and rethrown
    /// on the next enqueue; it must surface as a conversion error.
    const auto status = run_conversion(12);
    ASSERT_TRUE(status.starts_with("error:")) << status;
}

TEST(HeadlessExit, ErrorCallbackSetsTerminateFlags) {
    TestWatchdog watchdog(kWaitDeadline * 3);
    set_fault_mode(FaultMode::fail_with_exception);

    const auto status = run_conversion(12, /*set_terminate_flags=*/true);
    ASSERT_TRUE(status.starts_with("error:")) << status;

    /// the headless wait loop in main.cpp spins on `terminate`; it must be
    /// released promptly once the error callback fired.
    const auto deadline = std::chrono::steady_clock::now() + kWaitDeadline;
    while (!BOOL_SETTING(terminate) && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(10ms);

    EXPECT_TRUE(BOOL_SETTING(terminate));
    EXPECT_TRUE(BOOL_SETTING(error_terminate));
}

namespace {

void run_work_queue_failure_case(std::function<void()> throwing_task) {
    auto future = gui::WorkProgress::add_queue("failing task", std::move(throwing_task));

    ASSERT_TRUE(cmn::is_future_ready<cmn::Milliseconds{kWaitDeadline}>(future))
        << "The work queue never finished the throwing task.";
    future.get();

    EXPECT_TRUE(BOOL_SETTING(error_terminate))
        << "A failed work-queue task in headless mode must set error_terminate.";
    EXPECT_TRUE(BOOL_SETTING(terminate));
    EXPECT_FALSE(BOOL_SETTING(auto_quit))
        << "auto_quit must be cleared, otherwise the headless wait loop spins forever.";

    gui::WorkProgress::stop();
}

} // namespace

TEST(WorkProgressFailures, HeadlessQueueExceptionSetsErrorTerminate) {
    TestWatchdog watchdog(kWaitDeadline * 2);
    register_data_locations_once();
    reset_global_settings();

    SETTING(nowindow) = true;
    SETTING(auto_quit) = true;
    SETTING(auto_train_on_startup) = false;
    SETTING(terminate) = false;
    SETTING(error_terminate) = false;

    run_work_queue_failure_case([]() {
        throw SoftException("fake ML failure in work queue");
    });
}

TEST(WorkProgressFailures, AutoTrainStartupFailureTerminates) {
    TestWatchdog watchdog(kWaitDeadline * 2);
    register_data_locations_once();
    reset_global_settings();

    SETTING(nowindow) = false;
    SETTING(auto_quit) = true;
    SETTING(auto_train_on_startup) = true;
    SETTING(terminate) = false;
    SETTING(error_terminate) = false;

    run_work_queue_failure_case([]() {
        throw U_EXCEPTION("auto_train failed on startup (fake)");
    });
}

namespace {

struct WorkProgressTestGuard {
    enum class InitialWorker { stopped, running };

    explicit WorkProgressTestGuard(InitialWorker worker = InitialWorker::running) {
        gui::WorkProgress::signal_shutdown(false);
        if(worker == InitialWorker::running)
            gui::WorkProgress::instance().start();
    }

    ~WorkProgressTestGuard() {
        gui::WorkProgress::signal_shutdown();
    }

    WorkProgressTestGuard(const WorkProgressTestGuard&) = delete;
    WorkProgressTestGuard& operator=(const WorkProgressTestGuard&) = delete;
};

void expect_rejected_work(std::future<void> future) {
    ASSERT_TRUE(future.valid());
    ASSERT_EQ(future.wait_for(std::chrono::seconds(0)), std::future_status::ready);
    EXPECT_THROW(future.get(), std::runtime_error);
}

struct PauseSubmissionOnCopy {
    PauseSubmissionOnCopy(std::once_flag& pause_once, std::promise<void>& copying,
                          std::shared_future<void> resume, std::atomic_bool& ran)
        : pause_once(pause_once), copying(copying), resume(std::move(resume)), ran(ran)
    { }

    PauseSubmissionOnCopy(PauseSubmissionOnCopy&&) = default;

    // The first WorkItem callback copy pauses the submission before it reaches the queue.
    PauseSubmissionOnCopy(const PauseSubmissionOnCopy& other)
        : pause_once(other.pause_once), copying(other.copying), resume(other.resume), ran(other.ran)
    {
        std::call_once(pause_once, [this]() {
            copying.set_value();
            resume.wait();
        });
    }

    void operator()() const {
        ran = true;
    }

    std::once_flag& pause_once;
    std::promise<void>& copying;
    std::shared_future<void> resume;
    std::atomic_bool& ran;
};

} // namespace

TEST(WorkProgressShutdown, RejectsFirstSubmissionAfterShutdown) {
    TestWatchdog watchdog(kWaitDeadline);
    WorkProgressTestGuard work_progress(WorkProgressTestGuard::InitialWorker::stopped);
    std::atomic_bool ran{false};

    gui::WorkProgress::signal_shutdown();
    gui::WorkProgress::instance().start();

    expect_rejected_work(gui::WorkProgress::add_queue("late job", [&]() { ran = true; }));
    EXPECT_FALSE(ran.load());
}

TEST(WorkProgressShutdown, StopsIdleWorkerAndRejectsWork) {
    TestWatchdog watchdog(kWaitDeadline);
    WorkProgressTestGuard work_progress;
    std::atomic_bool ran{false};

    gui::WorkProgress::signal_shutdown();

    expect_rejected_work(gui::WorkProgress::add_queue("late job", [&]() { ran = true; }));
    EXPECT_FALSE(ran.load());
}

TEST(WorkProgressShutdown, DrainsRunningAndQueuedWork) {
    TestWatchdog watchdog(kWaitDeadline);
    WorkProgressTestGuard work_progress;
    std::promise<void> running;
    auto started = running.get_future();
    std::promise<void> release_running_job;
    auto resume = release_running_job.get_future().share();
    auto first = gui::WorkProgress::add_queue("running job", [&, resume]() {
        running.set_value();
        resume.wait();
    });
    started.get();
    std::atomic_bool queued_job_ran{false};
    auto second = gui::WorkProgress::add_queue("queued job", [&]() { queued_job_ran = true; });
    EXPECT_EQ(second.wait_for(std::chrono::seconds(0)), std::future_status::timeout);

    auto shutdown = std::async(std::launch::async, []() { gui::WorkProgress::signal_shutdown(); });
    release_running_job.set_value();
    shutdown.get();

    ASSERT_EQ(first.wait_for(std::chrono::seconds(0)), std::future_status::ready);
    ASSERT_EQ(second.wait_for(std::chrono::seconds(0)), std::future_status::ready);
    EXPECT_NO_THROW(first.get());
    EXPECT_NO_THROW(second.get());
    EXPECT_TRUE(queued_job_ran.load());
}

TEST(WorkProgressShutdown, RejectsSubmissionThatReachesQueueAfterShutdown) {
    TestWatchdog watchdog(kWaitDeadline);
    WorkProgressTestGuard work_progress(WorkProgressTestGuard::InitialWorker::stopped);
    std::once_flag pause_once;
    std::promise<void> copying;
    auto copy_started = copying.get_future();
    std::promise<void> release_submission;
    std::atomic_bool ran{false};
    std::function<void()> callback = PauseSubmissionOnCopy{
        pause_once, copying, release_submission.get_future().share(), ran
    };
    auto submission = std::async(std::launch::async, [&]() {
        return gui::WorkProgress::add_queue("in-flight job", callback);
    });
    copy_started.get();

    gui::WorkProgress::signal_shutdown();
    release_submission.set_value();

    expect_rejected_work(submission.get());
    EXPECT_FALSE(ran.load());
}

TEST(WorkProgressShutdown, ConcurrentStartupAndShutdownComplete) {
    TestWatchdog watchdog(kWaitDeadline);
    WorkProgressTestGuard work_progress(WorkProgressTestGuard::InitialWorker::stopped);
    std::promise<void> release_threads;
    auto begin = release_threads.get_future().share();
    auto startup = std::async(std::launch::async, [begin]() {
        begin.wait();
        gui::WorkProgress::instance();
    });
    auto shutdown = std::async(std::launch::async, [begin]() {
        begin.wait();
        gui::WorkProgress::signal_shutdown();
    });

    release_threads.set_value();

    startup.get();
    shutdown.get();
    std::atomic_bool ran{false};
    expect_rejected_work(gui::WorkProgress::add_queue("late job", [&]() { ran = true; }));
    EXPECT_FALSE(ran.load());
}

TEST(WorkProgressShutdown, OrdinaryStopStillAllowsRestart) {
    TestWatchdog watchdog(kWaitDeadline);
    WorkProgressTestGuard work_progress(WorkProgressTestGuard::InitialWorker::stopped);

    gui::WorkProgress::add_queue("initial job", []() {}).get();
    gui::WorkProgress::stop();

    std::atomic_bool ran{false};
    auto restarted = gui::WorkProgress::add_queue("job after ordinary stop", [&]() { ran = true; });
    EXPECT_NO_THROW(restarted.get());
    EXPECT_TRUE(ran.load());
}

TEST(WorkProgressShutdown, ClearingShutdownAllowsRestart) {
    TestWatchdog watchdog(kWaitDeadline);
    WorkProgressTestGuard work_progress(WorkProgressTestGuard::InitialWorker::stopped);
    std::atomic_bool rejected_job_ran{false};
    gui::WorkProgress::signal_shutdown();
    expect_rejected_work(gui::WorkProgress::add_queue("job during shutdown", [&]() {
        rejected_job_ran = true;
    }));

    gui::WorkProgress::signal_shutdown(false);
    std::atomic_bool restarted_job_ran{false};
    auto restarted = gui::WorkProgress::add_queue("job after clearing shutdown", [&]() {
        restarted_job_ran = true;
    });

    EXPECT_NO_THROW(restarted.get());
    EXPECT_TRUE(restarted_job_ran.load());
    EXPECT_FALSE(rejected_job_ran.load());
}
