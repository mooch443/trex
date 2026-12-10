#pragma once

#include <commons.pc.h>
#include <misc/frame_t.h>
#include <misc/ranges.h>
#include <misc/vec2.h>
#include <pv.h>
#include <core/DetectionTypes.h>

namespace track {

class Tracker;

/**
 * Thread-safe provider for the uniqueness graph and timeline of one recording.
 * The first request for a VI revision queues the accumulation pipeline to
 * generate discrimination images and predict uniqueness for each sampled frame.
 * Both views retain the same immutable result while that revision is current.
 */
class UniquenessProvider
{
public:
    struct Result {
        std::shared_ptr<const vi::VIWeights> weights; // Model used to predict the samples.
        std::vector<cmn::Vec2> points;    // Frame and uniqueness, sorted by frame.
    };

    explicit UniquenessProvider(std::weak_ptr<Tracker>, std::weak_ptr<pv::File> video_source);

    [[nodiscard]] cmn::Range<cmn::Frame_t> tracked_range() const;

    /** Returns the current result, or an empty pointer while waiting for valid
     *  weights or predictions. A failed calculation is retried on a new revision. */
    [[nodiscard]] std::shared_ptr<const Result> request_update();

private:
    struct State;
    std::shared_ptr<State> _state;
    std::weak_ptr<pv::File> _video_source;
    std::weak_ptr<Tracker> _tracker;
    std::future<void> _running;
};

} // namespace track
