#pragma once

#include <commons.pc.h>
#include <file/PathArray.h>
#include <misc/frame_t.h>
#include <core/TaskPipeline.h>

namespace track {

/// The settings scene owns the selection and detector lifetime. Each video adapter
/// shares that detector and binds its frame callback to the input it opened.
class DetectionPreview {
public:
    /// Construct on the GUI thread. The scene uses the default constructor and
    /// adapters pass their source so frames can be matched to the current selection.
    explicit DetectionPreview(const cmn::file::PathArray& source = {});

    struct Result {
        /// Masks use crop-local coordinates. Keep the geometry and detector used
        /// for this frame so drawing it does not depend on the current settings.
        cv::Size scaled_size;
        cv::Rect crop;
        detect::ObjectDetectionFormat_t format;
        detect::ObjectDetectionType_t type;
        cmn::SegmentationData detections;
    };

    std::optional<Result> preprocess(cmn::Frame_t, const cv::Mat&) const;

    /// Paint using the crop and scale that produced the detections. The video
    /// worker owns the display frame and may reuse it as soon as this call returns.
    void colorize(const Result&, cv::Mat&) const;

    glz::generic object_json(const Result&) const;

    /// Publish a validated input or camera token. An empty path suspends preview
    /// while settings checks the next selection.
    void set_source(const cmn::file::PathArray&);

    /// Called on the Python thread before the settings model probe initializes YOLO.
    /// The next YOLO preview frame loads the selected model again.
    void release_yolo();

    /// Close the shared preview for all its adapters and wait for backend cleanup
    /// before the next scene can initialize detection.
    void close();

private:
    struct Data;
    std::shared_ptr<Data> _data;
    cmn::file::PathArray _input;
};

}
