#include "VideoVideoSource.h"
#ifdef __EMSCRIPTEN__
#include <malloc.h>
#include <emscripten/emscripten.h>

namespace {
enum class MoviePhase : uint32_t { Disabled, Armed, Waiting, Opening };
std::atomic<MoviePhase> movie_phase{MoviePhase::Disabled};
std::atomic<MoviePhase> png_phase{MoviePhase::Disabled};
std::atomic<uint32_t> source_buffers{0}, source_bytes{0};

struct SourcePixels {
    const uint32_t bytes;
    explicit SourcePixels(uint32_t size) : bytes(size) {
        source_bytes += bytes;
        ++source_buffers;
    }
    ~SourcePixels() {
        --source_buffers;
        source_bytes -= bytes;
    }
};
}

// Only diagnostics.html calls this export, starting before main launches the preloader.
extern "C" EMSCRIPTEN_KEEPALIVE const uint32_t* trex_welcome_diagnostics() {
    auto disabled = MoviePhase::Disabled;
    if(movie_phase.compare_exchange_strong(disabled, MoviePhase::Armed))
        png_phase = MoviePhase::Armed;
    const auto heap = mallinfo();
    static uint32_t snapshot[6];
    snapshot[0] = heap.uordblks;
    snapshot[1] = heap.fordblks;
    snapshot[2] = source_buffers.load();
    snapshot[3] = source_bytes.load();
    snapshot[4] = static_cast<uint32_t>(movie_phase.load());
    snapshot[5] = static_cast<uint32_t>(png_phase.load());
    return snapshot;
}

#endif

VideoSourceVideoSource::VideoSourceVideoSource(VideoSource&& source)
    : AbstractBaseVideoSource({ .base = file::PathArray::from_files({source.base()}),
                                .resolution = source.size(),
                                .framerate = source.framerate(),
                                .finite = true,
                                .length = source.length()}),
        source(std::move(source))
{ }

VideoSourceVideoSource::~VideoSourceVideoSource() {
    quit();
}

AbstractBaseVideoSource::VideoFrame_t VideoSourceVideoSource::fetch_next() {
    try {
        if(not i.valid())
            i = 0_f;
        if (i >= this->source.length()) {
            if(_loop.load() && i > 0_f)
                i = 0_f;
            else
                return ReachedEOF_t{};
        }

        auto index = i++;
        auto buffer = mat_buffers.get(source.size(), source_location::current());
        if(not buffer)
            throw U_EXCEPTION("Failed to get buffer");

        //if(not tmp)
        //    tmp = MAKE_GPU_MAT;
        //if(not tmp)
        //    throw U_EXCEPTION("Failed to get tmp");

        if(buffer->cols != source.size().width or buffer->rows != source.size().height)
            buffer->create(source.size().height, source.size().width, CV_8UC4);
        //if (tmp->cols != source.size().width or tmp->rows != source.size().height)
        //    tmp->create(source.size().height, source.size().width, CV_8UC4);
        
        try {
            //thread_print("Reading index = ", index);
            source.frame(index, *buffer);
        }
        catch (const std::exception& ex) {
            return std::unexpected(ex.what());
        }

        //if (detection_type() != ObjectDetectionType::yolo) 
        /*{
            cv::cvtColor(*buffer, *tmp, cv::COLOR_BGR2RGB);
            std::swap(buffer, tmp);
        }*/

        if (not buffer || buffer->empty())
            return std::unexpected("Failed to read frame");

#ifdef __EMSCRIPTEN__
        // A pooled Mat can be reused or shared. Count its backing storage once
        // until OpenCV releases it, leaving custom allocator contexts untouched.
        if(auto* pixels = buffer->u;
           movie_phase != MoviePhase::Disabled && pixels && not pixels->allocatorContext)
        {
            pixels->allocatorContext = std::make_shared<SourcePixels>(pixels->size);
        }
#endif
        
        return VideoFrame{
            .index = index,
            .buffer = std::move(buffer)
        };
    }
    catch (const std::exception& e) {
        return std::unexpected(e.what());
    }
}

std::string VideoSourceVideoSource::toStr() const {
    return "VideoSourceVideoSource<"+Meta::toStr(source)+">";
}

uint8_t VideoSourceVideoSource::channels() const {
	return required_storage_channels(source.colors());
}

std::set<std::string_view> VideoSourceVideoSource::recovered_errors() const {
    return source.recovered_errors();
}
