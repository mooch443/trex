#include "UniquenessProvider.h"
#include <core/BackgroundTask.h>
#include <ml/AccumulationRuntime.h>
#include <ml/VisualIdentification.h>
#include <tracking/Tracker.h>

using namespace cmn;

namespace track {

struct UniquenessProvider::State {
    std::mutex mutex;
    std::optional<uint64_t> revision;
    std::shared_ptr<const Result> result;
};

UniquenessProvider::UniquenessProvider(std::weak_ptr<Tracker> tracker, std::weak_ptr<pv::File> video_source)
    : _state(std::make_shared<State>()), _video_source(std::move(video_source)), _tracker(std::move(tracker))
{}

Range<Frame_t> UniquenessProvider::tracked_range() const {
    if(auto tracker = _tracker.lock()) {
        const auto start = tracker->frames().start_frame();
        const auto end = tracker->frames().end_frame();
        if(start.valid() && end >= start)
            return Range<Frame_t>(start, end);
    }
    return {};
}

std::shared_ptr<const UniquenessProvider::Result> UniquenessProvider::request_update()
{
#if COMMONS_NO_PYTHON
    return {};
#else
    const auto status = Python::VINetwork::status();

    std::lock_guard guard(_state->mutex);
    if(status.busy || not status.has_weights() || not tracked_range().end.valid()) {
        _state->revision.reset();
        _state->result.reset();
        return {};
    }

    if(_state->revision == status.revision)
        return _state->result;

    _state->result.reset();
    if(_running.valid() && not cmn::is_future_ready(_running))
        return {};

    _running = background_task::add_queue("uniqueness calc", [
        state = _state, tracker = _tracker, video_source = _video_source, status
    ]() {
        const auto inputs_still_current = [&] {
            const auto current = Python::VINetwork::status();
            return not current.busy && current.revision == status.revision;
        };

        std::shared_ptr<Result> result;
        try {
            auto video = video_source.lock();
            auto tracked = tracker.lock();
            if(not video || not tracked || not inputs_still_current())
                return;

            // Generate discrimination crops for this revision, then predict on those same crops.
            accumulation_runtime::setup();
            auto [data, images, frame_map] = accumulation_runtime::generate_discrimination_data(*tracked, *video);
            if(not inputs_still_current())
                return;
            if(images.empty())
                throw SoftException("No samples collected in UniquenessProvider.");

            auto [uniqueness, values, average] = accumulation_runtime::calculate_uniqueness(false, images, frame_map);
            result = std::make_shared<Result>();
            result->weights = status.weights;
            result->points.reserve(values.size());
            for(const auto& [frame, value] : values)
                result->points.emplace_back(frame.get(), value);
            std::ranges::sort(result->points, {}, &Vec2::x);
        } catch(const std::exception& e) {
            FormatWarning("Could not calculate uniqueness: ", e.what());
            result.reset();
        }

        // Cache success or failure for this revision. An interrupted calculation can be requested again.
        if(inputs_still_current()) {
            std::lock_guard lock(state->mutex);
            state->revision = status.revision;
            state->result = std::move(result);
        }
    });
    return {};
#endif
}

} // namespace track
