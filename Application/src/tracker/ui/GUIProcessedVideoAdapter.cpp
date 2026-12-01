#include "GUIProcessedVideoAdapter.h"
#include <ui/DetectionPreview.h>
#include <file/PathArray.h>
#include <gui/IMGUIBase.h>

namespace cmn::gui {

// Capture the opened path on the GUI thread so the frame callback can identify
// its source without reading the adapter's mutable path on the video worker.
static auto processing_callback(const file::PathArray& path) {
    return [preview = track::DetectionPreview(path)](Frame_t index, cv::Mat& frame) {
        auto data = preview.preprocess(index, frame);
        if(data)
            preview.colorize(data.value(), frame);
    };
}

GUIProcessedVideoAdapter::GUIProcessedVideoAdapter(const file::PathArray& array,
                                 IMGUIBase* queue,
                                 std::function<void(VideoInfo)> callback)
    : GUIVideoAdapter(array, queue, std::move(callback))
{
    _video_loop.set_processing_callback(processing_callback(array));
}

GUIProcessedVideoAdapter::~GUIProcessedVideoAdapter() {

}

void GUIProcessedVideoAdapter::update() {
    //Print("*** UPDATE");
    static constexpr double fade_steps = 10.0;

    if(not _latest_image
       || _fade_percent >= fade_steps)
    {
        auto frame = _video_loop.get_if_ready();
        if(frame.ptr) {
            /// did we get something back? yes if there was
            /// already a preview image. -> return it
            if(_latest_image.ptr)
                _video_loop.move_back(std::move(_latest_image.ptr));
            _latest_image = std::move(frame);
            _fade_percent = 0;

            auto info = _current_info.getIfChanged();
            if(info) {
                _video_loop.set_processing_callback(processing_callback(_array));
                _video_size = _latest_image.resolution;

                if(_open_callback)
                    _open_callback(info.value());

                if(_latest_image) {
                    Image::Ptr ptr = Image::Make(_latest_image.ptr->rows,
                                                 _latest_image.ptr->cols,
                                                 _latest_image.ptr->dims);
                    ptr->set_to(0);
                }
            }

            set_animating(true);
        }
    }

    OpenContext([this]{
        advance_wrap(_image);
    });

    /// fade to the current image
    if(_fade_percent < fade_steps
       && _latest_image)
    {
        _fade_percent += 1;
        if(_fade_percent > fade_steps) {
            _fade_percent = fade_steps;
        }

        if(_current_alpha != _target_alpha) {
            auto d = (_target_alpha - _current_alpha);
            //auto dt = timer.elapsed();
            auto a = _current_alpha + d * 0.1_F;
            _current_alpha = saturate(a, 0_F, 1_F);
        }

        if(_fade_percent == fade_steps && abs(_current_alpha - _target_alpha) < 0.001)
        {
            _current_alpha = _target_alpha;
            set_animating(false);
        }
        //if(_fade_percent > 1)
        //    Print("fade percent ", _fade_percent, " ", _array);

        if(not _buffer)
            _buffer = Image::Make();
        if(_buffer->dimensions() != _latest_image.ptr->dimensions()
           || _buffer->dims != _latest_image.ptr->dims)
        {
            _buffer->create(_latest_image.ptr->rows,
                            _latest_image.ptr->cols,
                            _latest_image.ptr->dims);
        }

        if(not _image.source()
           || _image.source()->dimensions() != _latest_image.ptr->dimensions()
           || _image.source()->dims != _latest_image.ptr->dims)
        {
            auto ptr = Image::Make(_latest_image.ptr->rows,
                                   _latest_image.ptr->cols,
                                   _latest_image.ptr->dims);
            ptr->set_to(0);
            if(_image.source() && not _image.source()->dimensions().empty()) {
                if(_image.source()->dims == ptr->dims) {
                    cv::resize(_image.source()->get(), ptr->get(), ptr->dimensions());
                } else if(_image.source()->dims == 1 && ptr->dims == 4) {
                    cv::Mat tmp;
                    cv::cvtColor(_image.source()->get(), tmp, cv::COLOR_GRAY2BGRA);
                    cv::resize(tmp, ptr->get(), ptr->dimensions());
                } else if(_image.source()->dims == 4 && ptr->dims == 1) {
                    cv::Mat tmp;
                    cv::cvtColor(_image.source()->get(), tmp, cv::COLOR_BGRA2GRAY);
                    cv::resize(tmp, ptr->get(), ptr->dimensions());

                } else {
                    /// dont know what to do :(
#ifndef NDEBUG
                    FormatWarning("Cannot convert between ", *_image.source(), " and ", *ptr);
#endif
                }
            }
            _image.set_source(std::move(ptr));
        }

        cv::addWeighted(_image.source()->get(), 0.9,
                        _latest_image.ptr->get(), 0.1,
                        0, _buffer->get());
        _image.exchange_with(std::move(_buffer));

        //auto blur = narrow_cast<float>(_video_loop.blur());
        _image.set_pos(_margins.pos());
        _image.set_color(White.alpha(saturate(_current_alpha * 255.f, 0.f, 255.f)));

        if(_latest_image.scale > 0)
            _image.set(Scale{1_F / (Float2_t)_latest_image.scale});
        else
            _image.set(Scale{1_F});

        if(not _image.source() || _image.source()->empty()) {
            set_size(_video_size/*.mul(_image.scale())*/ + _margins.size() + Size2(_margins.pos()));
        } else {
            set_size(_image.size().mul(_image.scale()) + _margins.size() + Size2(_margins.pos()));
        }
    }
}

}
