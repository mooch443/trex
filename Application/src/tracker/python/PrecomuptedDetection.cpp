#include "PrecomuptedDetection.h"
#include <python/PipelineRegistry.h>
#include <file/PathArray.h>
#include <misc/Timer.h>
#include <core/SizeFilters.h>
#include <core/TrackingSettings.h>
#include <file/CSVReader.h>
#include <core/indicators.h>
#include <core/TerminalProgress.h>
#include <file/DataLocation.h>
#include <misc/ProtectedProperty.h>

namespace ind = indicators;

namespace track {

struct PrecomputedDetection::Data {
    gpuMat _gpu;
    gpuMat _float_average;
    std::optional<Background> _background;
    ProtectedProperty<std::optional<float>> _precompute_percent;
    
    std::optional<std::future<std::expected<PrecomputedDetectionCache, std::string>>> _frame_data_loader;
    
    
    void set(Image::Ptr&&, meta_encoding_t::Class);
    
    bool has_background() const {
        std::shared_lock guard(_background_mutex);
        return _background.has_value();
    }
    void set_background(Bounds bounds, Image::Ptr&& background, meta_encoding_t::Class meta_encoding) {
        std::unique_lock guard(_background_mutex);
        _background.emplace(bounds, std::move(background), meta_encoding);
    }
    
    std::shared_mutex _data_mutex;
    std::optional<file::PathArray> _filename;
    
    std::optional<PrecomputedDetectionCache> _frame_data_cache;
    
    void set(file::PathArray&& filename) {
        std::unique_lock guard{_data_mutex};
        if(_filename != filename) {
            _filename = std::move(filename);
            _frame_data_cache.reset();
            
            if(_frame_data_loader.has_value()
               && _frame_data_loader->valid())
            {
                try {
                    _frame_data_loader->get();
                } catch(...) {
                    FormatExcept("Failed to load frame_data that was still in the queue.");
                }
            }
            
            _frame_data_loader = std::async(std::launch::async, [this]()
            {
                set_thread_name("precomputed::buildCache");
                return preload_file();
            });
        }
    }
    
    double _time{0.0}, _samples{0.0};
    mutable std::shared_mutex _time_mutex, _background_mutex, _gpu_mutex;
    
    double fps() {
        std::shared_lock guard(_time_mutex);
        if(_samples == 0)
            return 0;
        return _time / _samples;
    }
    void add_time_sample(double sample) {
        std::unique_lock guard(_time_mutex);
        _time += sample;
        _samples++;
    }
    
    std::expected<PrecomputedDetectionCache, std::string> preload_file() noexcept;
};

file::Path PrecomputedDetectionCache::expected_cache_location(const file::PathArray& input) {
    auto base = file::Path(file::find_basename(input));
    if(not base.has_extension("csv"))
        base = base.add_extension("pdcache");
    else
        base = base.replace_extension("pdcache");
    return file::DataLocation::parse("output", file::Path(base.filename()));
}

PrecomputedDetectionCache::PrecomputedDetectionCache( file::PathArray csv_path)
  : _cache_path(expected_cache_location(csv_path)),
    _df(_cache_path)
{
    csv_path = csv_path.resolve_if();
    if(csv_path.empty())
        throw InvalidArgumentException("No CSV files matched detect_precomputed_file.");
    
    const auto tests = std::to_array<file::PathArray>({
        file::DataLocation::parse("input", csv_path),
        file::DataLocation::parse("output", csv_path)
    });
    
    auto input = tests.front();
    for(auto &&p : tests) {
        if(std::all_of(p.begin(), p.end(), [](const file::Path& p){
            return p.is_regular();
        })) {
            input = std::move(p);
            break;
        }
    }
    
    FileSize total{0};
    for(auto &p : input) {
        total.bytes += p.file_size();
    }
    Print(" * Loading ", input, " precomputed data (", total, ")...");
    uint64_t csv_hash = computeFileHash(input);

    bool needs_rebuild = true;
    if (_cache_path.exists()) {
        // open header to check hash
        const auto individual_image_size = READ_SETTING_WITH_DEFAULT(individual_image_size, Size2(80,80));
        try {
            cmn::DataFormat tmp(_cache_path);
            tmp.start_reading();
            
            Header hdr;
            tmp.read(hdr.magic);
            tmp.read(hdr.file_hash);
            tmp.read(hdr.index_count);
            
            if(hdr.magic.parts.ver >= 2) {
                tmp.read(hdr.crop_width);
                tmp.read(hdr.crop_height);
            } else {
                hdr.crop_width = individual_image_size.width;
                hdr.crop_height = individual_image_size.height;
            }
            
            tmp.close();
            
            // Reject newer cache versions here to force rebuild rather than crash later.
            if (hdr.magic.parts.ver > current_version) {
                needs_rebuild = true;
            } else if (std::memcmp(hdr.magic.parts.tag,"PDC",3)==0
                //&& hdr.magic.parts.ver == current_version
                && hdr.file_hash==csv_hash
                && hdr.crop_width == individual_image_size.width
                && hdr.crop_height == individual_image_size.height)
            {
                needs_rebuild = false;
            }
        } catch(...) {
            /// rebuild it
        }
    }
    if (needs_rebuild) {
        if(not _cache_path.remove_filename().create_folder())
            throw RuntimeError("Cannot create cache directory for ", _cache_path, ".");
        auto temporary = _cache_path.add_extension("tmp01");
        try {
            buildCache(input, temporary, csv_hash);
            if(not temporary.move_to(_cache_path))
                throw RuntimeError("Cannot move ", temporary, " to ", _cache_path, ".");
        } catch(...) {
            if(temporary.is_regular())
                temporary.delete_file();
            throw;
        }
    }

    _df.start_reading();
    _df.hint_access_pattern(cmn::DataFormat::AccessPattern::Sequential);
    _map_ptr  = _df.data();
    _map_size = _df.reading_file_size();
    assert(_df.supports_fast());

    const Header* hdr = reinterpret_cast<const Header*>(_map_ptr);
    if (std::memcmp(hdr->magic.parts.tag, "PDC", 3) != 0
        || hdr->magic.parts.ver > current_version)
    {
        throw RuntimeError("Invalid cache file format");
    }
    
    const FileIndexEntry* fe = reinterpret_cast<const FileIndexEntry*>(_map_ptr + sizeof(Header));
    _index_entries.resize(hdr->index_count);
    for (uint32_t i = 0; i < hdr->index_count; ++i) {
        _index_entries[i] = IndexEntry{
            Frame_t{fe[i].frame},   // rebuild strong type
            fe[i].count,
            fe[i].offset
        };
    }

    for(auto &e : _index_entries) {
        if(not e.frame.valid()) {
            FormatWarning("Frame number is invalid: ", e.frame, " for ", e.offset, " and ", e.count);
            continue;
        }
        _index_map[e.frame] = Offsets{
            .offset = e.offset,
            .count = e.count
        };
    }
}

std::optional<PrecomputedDetection::frame_data_t::mapped_type> PrecomputedDetectionCache::get_frame_data(Frame_t frame) {
    if(auto it = _index_map.find(frame);
       it != _index_map.end())
    {
        const auto& offsets = it->second;
        const char* ptr = _map_ptr + offsets.offset;

        frame_data_t::mapped_type objs;
        for (uint32_t i = 0; i < offsets.count; ++i) {
            float x = *reinterpret_cast<const float*>(ptr); ptr += sizeof(float);
            float y = *reinterpret_cast<const float*>(ptr); ptr += sizeof(float);
            float w = *reinterpret_cast<const float*>(ptr); ptr += sizeof(float);
            float h = *reinterpret_cast<const float*>(ptr); ptr += sizeof(float);
            objs.emplace_back(x, y, w, h);
        }
        return objs;
    }

    return std::nullopt;
}

// Hash each CSV in order, sampling the start, middle and end of large files.
uint64_t PrecomputedDetectionCache::computeFileHash(const file::PathArray& input)
{
    constexpr uint64_t block = 64 * 1024;
    std::vector<char> buffer(block);
    uint64_t hash = 14695981039346656037ULL;
    auto mix = [&](uint64_t value) {
        hash = (hash ^ value) * 1099511628211ULL;
    };

    mix(input.size());
    for(const auto& p : input) {
        const uint64_t size = p.file_size();
        mix(size);
        cmn::DataFormat csv(p);
        csv.start_reading();
        auto sample = [&](uint64_t offset) {
            const auto count = std::min(block, size - offset);
            csv.seek(offset);
            csv.read_data(count, buffer.data());
            for(uint64_t i = 0; i < count; ++i)
                mix(static_cast<unsigned char>(buffer[i]));
        };

        if(size <= 3 * block) {
            for(uint64_t offset = 0; offset < size; offset += block)
                sample(offset);
        } else {
            sample(0);
            sample((size - block) / 2);
            sample(size - block);
        }
    }
    return hash;
}

struct HeaderMapping {
    std::optional<size_t> x_idx, y_idx, w_idx, h_idx, frame_idx;
    size_t required_columns = 0;
    std::optional<std::string_view> x_name, y_name, w_name, h_name, frame_name;
    bool is_centroid = true;
};

HeaderMapping map_to_header(const std::vector<std::string>& header) {
    HeaderMapping mapping;
    
    for(size_t i=0; i < header.size(); ++i) {
        auto &name = header[i];
        if(match_name({'x'}, name, mapping.x_name)) {
            mapping.x_idx = i;
        } else if(match_name({'y'}, name, mapping.y_name)) {
            mapping.y_idx = i;
        } else if(match_name({"w", "width"}, name, mapping.w_name)) {
            mapping.w_idx = i;
        } else if(match_name({"h", "height"}, name, mapping.h_name)) {
            mapping.h_idx = i;
        } else if(match_name({"frame"}, name, mapping.frame_name)) {
            mapping.frame_idx = i;
        }
    }
    
    if (not mapping.x_idx || not mapping.y_idx)
        throw InvalidArgumentException("Missing X or Y column in CSV");
    if (not mapping.frame_idx)
        throw InvalidArgumentException("Missing frame column in CSV");
    mapping.required_columns = 1 + std::max({*mapping.frame_idx, *mapping.x_idx, *mapping.y_idx,
                                             mapping.w_idx.value_or(0), mapping.h_idx.value_or(0)});
    
    if (mapping.w_idx
        && mapping.h_idx
        && not utils::contains(utils::lowercase(*mapping.x_name), "centroid"))
    {
        mapping.is_centroid = false;
    }
    
    return mapping;
}

void PrecomputedDetectionCache::buildCache(const file::PathArray& csv_path, const file::Path& cache_path, uint64_t csv_hash) {
    // Detect columns
    CSVStreamReader reader1(csv_path[0], ',', true);
    (void)map_to_header(reader1.header());
    
    PrecomputedDetection::data()._precompute_percent.set(float(0));
    
    Size2 default_size;
    if (GlobalSettings::is_type<Size2>("individual_image_size"))
        default_size = READ_SETTING(individual_image_size, Size2);
    else {
        default_size = Size2(80, 80);
        FormatWarning("[precomputed] individual_image_size is not set.");
    }

    cmn::terminal::progress::ConsoleCursorGuard cursor_guard(false);
    ind::ProgressSpinner prog{
        ind::option::ForegroundColor{ind::Color::white},
        ind::option::PostfixText{"Counting CSV rows..."},
        ind::option::ShowPercentage{true},
        ind::option::SpinnerStates{cmn::terminal::progress::spinner_states()},
        ind::option::FontStyles{std::vector<ind::FontStyle>{ind::FontStyle::bold}}
    };

    // First pass: count objects per frame
    std::unordered_map<Frame_t, uint32_t> counts;
    Timer timer;
    uint64_t counted_rows = 0;
    
    {
        size_t num_files = csv_path.size();
        size_t i = 0;
        std::vector<std::string> row;
        
        for(auto &p : csv_path) {
            CSVStreamReader reader(p, ',', true);
            auto mapping = map_to_header(reader.header());
            
            while (reader.hasNext()) {
                row = reader.nextRow();
                if(row.size() < mapping.required_columns)
                    throw InvalidArgumentException("Truncated detection row in ", p, ": expected at least ", mapping.required_columns, " columns, got ", row.size(), ".");
                ++counted_rows;
                
                double rf = std::stod(row[*mapping.frame_idx]);
                if (rf < 0) continue;
                if(rf >= double(std::numeric_limits<uint32_t>::max())) {
                    static bool warning_issued = false;
                    if(not warning_issued) {
                        FormatWarning("CSV provided frame number ", rf, " which is too large to be represented.");
                        warning_issued = true;
                    }
                    continue;
                }
                
                auto frame = Frame_t{static_cast<uint32_t>(rf)};
                assert(frame.valid());
                counts[frame]++;
                
                if (timer.elapsed() >= cmn::terminal::progress::interval_seconds()) {
                    prog.set_option(ind::option::PostfixText{"Counting CSV rows ("+Meta::toStr(counted_rows)+")..."});
                    prog.tick();
                    timer.reset();
                }
            }
            
            prog.set_progress(double(i) / double(num_files) * 100);
            ++i;
        }
    }
    
    {
        prog.set_option(ind::option::ForegroundColor{ind::Color::green});
        prog.set_option(ind::option::PrefixText{"✔"});
        prog.set_option(ind::option::ShowSpinner{false});
        prog.set_option(ind::option::PostfixText{"Done."});
        prog.mark_as_completed();
    }

    // Sort frames and prepare index entries
    std::vector<Frame_t> frames;
    frames.reserve(counts.size());
    for (auto& kv : counts) frames.push_back(kv.first);
    std::sort(frames.begin(), frames.end());

    std::vector<IndexEntry> entries;
    entries.reserve(frames.size());
    
    const uint64_t content_offset =
            sizeof(Header) + sizeof(FileIndexEntry) * frames.size();
    
    uint64_t offset = content_offset;
    for (Frame_t f : frames) {
        uint32_t cnt = counts[f];
        entries.push_back({f, cnt, offset});
        offset += uint64_t(cnt) * sizeof(float) * 4;
    }
    uint32_t index_count  = static_cast<uint32_t>(entries.size());
    uint64_t total_size   = offset;

    // Preallocate and map file
#ifdef _WIN32
    HANDLE hFile = CreateFileA(
        cache_path.c_str(),
        GENERIC_WRITE | GENERIC_READ,
        0,
        NULL,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        NULL
    );
    if (hFile == INVALID_HANDLE_VALUE) {
        throw RuntimeError("Cannot open cache for writing");
    }
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(total_size);
    if (SetFilePointerEx(hFile, li, NULL, FILE_BEGIN) == 0 || SetEndOfFile(hFile) == 0) {
        CloseHandle(hFile);
        throw RuntimeError("Cannot size cache file");
    }
    CloseHandle(hFile);
#else
    int fd = ::open(cache_path.c_str(), O_RDWR | O_CREAT, 0666);
    if (fd < 0) throw RuntimeError("Cannot open cache for writing");
    if (::ftruncate(fd, (off_t)total_size) != 0) { ::close(fd); throw RuntimeError("Cannot size cache file"); }
    ::close(fd);
#endif
    
    auto bar = cmn::terminal::progress::make_progress_bar({
        .width = 40,
        .postfix = "Writing cache...",
        .show_elapsed_time = true,
        .show_remaining_time = true
    });

    bar.set_progress(0);

    cmn::DataFormat df(cache_path);
    df.start_writing(true);

    // Write header
    Header hdr{};
    hdr.magic.parts.tag[0] = 'P';
    hdr.magic.parts.tag[1] = 'D';
    hdr.magic.parts.tag[2] = 'C';
    hdr.magic.parts.ver    = current_version;
    hdr.file_hash     = csv_hash;
    hdr.index_count   = index_count;
    hdr.crop_width = default_size.width;
    hdr.crop_height = default_size.height;
    
    df.write(hdr);

    // Second pass: write object data
    // Build quick lookup from frame → IndexEntry
    std::unordered_map<Frame_t, const IndexEntry*> idx_lookup;
    for (const auto& e : entries)
        idx_lookup.emplace(e.frame, &e);
    
    // Write index table
    for (auto& e : entries) {
        FileIndexEntry fe{ e.frame.valid() ? static_cast<uint32_t>(e.frame.get()) : uint32_t(-1), e.count, e.offset };
        df.write(fe);
    }
    
    assert(content_offset == df.tell());

    // Remaining objects to write per frame (initialised with the counts)
    auto remaining = counts;          // copy – we will decrement
    size_t i = 0;
    size_t bar_spinner_index = 0;
    std::vector<std::string> row;
    
    for(auto &p: csv_path) {
        CSVStreamReader reader(p, ',', true);
        auto mapping = map_to_header(reader.header());
        
        while (reader.hasNext()) {
            row = reader.nextRow();
            if(row.size() < mapping.required_columns)
                throw InvalidArgumentException("Truncated detection row in ", p, ": expected at least ", mapping.required_columns, " columns, got ", row.size(), ".");
            ++i;
            
            double rf = std::stod(row[*mapping.frame_idx]);
            if (rf < 0) continue;
            if(rf >= double(std::numeric_limits<uint32_t>::max())) {
                static bool warning_issued = false;
                if(not warning_issued) {
                    FormatWarning("CSV provided frame number ", rf, " which is too large to be represented.");
                    warning_issued = true;
                }
                continue;
            }
            
            auto f = Frame_t{static_cast<uint32_t>(rf)};
            assert(f.valid());
            
            float x = std::stof(row[*mapping.x_idx]);
            float y = std::stof(row[*mapping.y_idx]);
            float w = mapping.w_idx ? std::stof(row[*mapping.w_idx]) : float(default_size.width);
            float h = mapping.h_idx ? std::stof(row[*mapping.h_idx]) : float(default_size.height);
            if (mapping.is_centroid) { x -= w * 0.5f; y -= h * 0.5f; }
            
            auto it = idx_lookup.find(f);
            if (it == idx_lookup.end()) continue;        // should not happen
            
            const IndexEntry* idx = it->second;
            uint32_t written = idx->count - remaining[f];          // objects already written
            uint64_t pos = idx->offset + uint64_t(written) * sizeof(float) * 4;
            
            df.seek(pos);
            df.write<float>(x);
            df.write<float>(y);
            df.write<float>(w);
            df.write<float>(h);
            
            if (--remaining[f] == 0) {
                remaining.erase(f);
                PrecomputedDetection::data()._precompute_percent.set( float(double(i) / double(counted_rows) * 100));
                cmn::terminal::progress::advance_progress_bar_spinner(bar, bar_spinner_index);
                bar.set_progress(double(i) / double(counted_rows) * 100);
            }
        }
    }
    df.stop_writing();
    
    bar.set_progress(100);
    bar.mark_as_completed();
    PrecomputedDetection::data()._precompute_percent.set(std::optional<float>{});
}

static PipelineManager<TileImage>& manager() {
    return detect::pipeline_manager(detect::ObjectDetectionType::precomputed);
}

PrecomputedDetection::PrecomputedDetection(file::PathArray&& path, Image::Ptr&& average, meta_encoding_t::Class meta_encoding) {
    detect::register_pipeline(
        detect::ObjectDetectionType::precomputed,
        1u,
        /*start_paused=*/true,
        [](std::vector<TileImage>&& images)
        {
            try {
                /// Wait until the background image has been generated.
                auto start_time = std::chrono::steady_clock::now();
                auto message_time = start_time;
                while(not data().has_background()
                      && not manager().is_terminated())
                {
                    std::this_thread::sleep_for(100ms);
                    
                    auto elapsed = std::chrono::steady_clock::now() - message_time;
                    if(std::chrono::duration_cast<std::chrono::seconds>(elapsed).count() > 30) {
                        FormatExcept("Background image not set in ",
                                     std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start_time).count(),
                                     " seconds. Waiting for background image...");
                        message_time = std::chrono::steady_clock::now();
                    }
                }
                
                start_time = std::chrono::steady_clock::now();
                while(data()._frame_data_loader.has_value()
                      && not manager().is_terminated())
                {
                    if(data()._frame_data_loader.has_value()
                       && data()._frame_data_loader->valid())
                    {
                        if(cmn::is_future_ready<1ms>(*data()._frame_data_loader))
                        {
                            auto result = data()._frame_data_loader->get();
                            if(result.has_value()) {
                                PrecomputedDetectionCache obj = std::move(result.value());
                                data()._frame_data_cache = std::move(obj);
                            } else {
                                data()._frame_data_cache.reset();
                                throw InvalidArgumentException("Cannot load file ", data()._filename, " into cache: ", no_quotes(result.error()));
                            }
                            break;
                        }
                        
                    } else {
                        /// then we remove it...
                        data()._frame_data_loader.reset();
                    }
                    
                    auto elapsed = std::chrono::steady_clock::now() - message_time;
                    if(std::chrono::duration_cast<std::chrono::seconds>(elapsed).count() > 30) {
                        FormatExcept("Loading the precomputed data is taking ",
                                     std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start_time).count(),
                                     " seconds already. Waiting...");
                        message_time = std::chrono::steady_clock::now();
                    }
                }
                
                if(not manager().is_terminated()) {
                    if(images.empty())
                        FormatExcept("Images is empty :(");
                    
                    PrecomputedDetection::apply(std::move(images));
                }
            } catch(...) {
                FormatExcept("Exception while trying to apply images.");
                for(auto &image : images) {
                    if(image.promise)
                        image.promise->set_exception(std::current_exception());
                    image.promise = nullptr;
                }
            }
        });

    data().set(std::move(average), meta_encoding);
    data().set(std::move(path));
}

void PrecomputedDetection::set_background(Image::Ptr && average, meta_encoding_t::Class meta_encoding) {
    data().set(std::move(average), meta_encoding);
    if(data().has_background())
        manager().set_paused(false);
}

std::optional<float> PrecomputedDetection::precomputing() {
    return {};
}

void PrecomputedDetection::Data::set(Image::Ptr&& average, meta_encoding_t::Class meta_encoding) {
    std::scoped_lock guard(_background_mutex, _gpu_mutex);
    Print("Setting background image to ", hex(average.get()));
    if(average) {
        const auto bounds = average->bounds();
        _background.emplace(bounds,
                            meta_encoding != meta_encoding_t::binary ? std::move(average) : nullptr,
                            meta_encoding);
    } else
        _background.reset();
    
    if(auto bg = _background ? _background->image().get() : nullptr;
       bg != nullptr)
    {
        bg->get().copyTo(_gpu);
        _gpu.convertTo(_float_average, CV_32FC(_gpu.channels()), 1.0 / 255.0);
    } else {
        _gpu.release();
        _float_average.release();
    }
    if(_background)
        manager().set_paused(false);
}

PrecomputedDetection::Data& PrecomputedDetection::data() {
    static Data _data;
    return _data;
}

std::future<SegmentationData> PrecomputedDetection::apply(TileImage &&tiled) {
    if(tiled.promise)
        throw U_EXCEPTION("Tiled.promise was already set.");
    return std::move(tiled).enqueue(manager());
}

void PrecomputedDetection::deinit() {
    detect::unregister_pipeline(detect::ObjectDetectionType::precomputed);
    std::unique_lock guard{data()._data_mutex};
    data()._filename.reset();
    data()._frame_data_cache.reset();
}

double PrecomputedDetection::fps() {
    return data().fps();
}

void convert_tile_to_rgb_or_gray(const Image::Ptr& image, cv::Mat& r3, meta_encoding_t::Class mode, const std::optional<uint8_t>& color_channel)
{
    static thread_local cv::Mat split_channels[4];
    
    if (mode == meta_encoding_t::r3g3b2) {
        if (image->dims == 3)
            convert_to_r3g3b2<3>(image->get(), r3);
        else if (image->dims == 4)
            convert_to_r3g3b2<4>(image->get(), r3);
        else
            throw U_EXCEPTION("Invalid number of channels (",image->dims,") in input image for the network.");
    }
    else if (mode == meta_encoding_t::gray
             || mode == meta_encoding_t::binary)
    {
        if(is_in(image->dims, 3u, 4u)) {
            if(not color_channel.has_value()
               || color_channel.value() >= 4)
            {
                if(image->dims == 3) {
                    cv::cvtColor(image->get(), r3, cv::COLOR_BGR2GRAY);
                } else /*if(image->dims == 4)*/ {
                    cv::cvtColor(image->get(), r3, cv::COLOR_BGRA2GRAY);
                }
                
            } else {
                
                cv::split(image->get(), split_channels);
                r3 = split_channels[color_channel.value()];
            }
            
        } else
            throw U_EXCEPTION("Invalid number of channels (",image->dims,") in input image for the network.");
    } else if(mode == meta_encoding_t::rgb8) {
        if(image->dims == 4)
            cv::cvtColor(image->get(), r3, cv::COLOR_BGRA2BGR);
        else
            throw U_EXCEPTION("Invalid number of channels (",image->dims,") in input image for the network.");
        
    } else
        throw U_EXCEPTION("Invalid image mode ", mode);
}

void PrecomputedDetection::apply(std::vector<TileImage> &&tiled) {
    Timer timer;
    const auto mode = Background::meta_encoding();
    //const auto cm_per_pixel = READ_SETTING(cm_per_pixel, Settings::cm_per_pixel_t);
    const auto detect_size_filter = READ_SETTING(detect_size_filter, SizeFilters);
    
    const auto color_channel = READ_SETTING(color_channel, std::optional<uint8_t>);
    
    const auto detect_threshold = READ_SETTING(detect_threshold, int);
    
    cmn::OutputInfo output_format{
        .channels = required_storage_channels(mode),
        .encoding = mode
    };
    
    if(not data()._frame_data_cache.has_value()) {
        FormatWarning("Frame data is empty for precomputed detection.");
        return;
    }
    
    auto &fdata = data()._frame_data_cache.value();
    
    size_t i = 0;
    for(auto &&tile : tiled) {
        std::vector<Bounds> all_objects;
        std::vector<blob::Pair> filtered, filtered_out;
        auto frame = Frame_t{tile.data.image->index()};
        
        if(auto frame_data = fdata.get_frame_data(frame);
           frame_data)
        {
            all_objects = std::move(frame_data.value());
        }
        
        /// Collect all tiles for this frame:
        assert(tile.data.tiles.empty() || tile.data.tiles.size() == tile.images.size());
        cv::Mat r3;
        
        for(size_t tdx = 0; tdx < tile.images.size(); ++tdx)
        {
            const auto& image = tile.images.at(tdx).image;
            convert_tile_to_rgb_or_gray(image, r3, mode, color_channel);
            
            if(r3.channels() == 0) {
                FormatExcept("The resulting image is of 0 dimensions.");
                convert_tile_to_rgb_or_gray(image, r3, mode, color_channel);
            }
            
            InputInfo input_format{
                .channels = static_cast<uint8_t>(r3.channels()),
                .encoding = r3.channels() == 1 ? meta_encoding_t::gray : meta_encoding_t::rgb8
            };
            
            if(input_format.channels == 0) {
                throw U_EXCEPTION("Empty channels");
            }
            
            assert(not r3.empty());
            Bounds bds;
            if(tile.data.tiles.size() <= tdx) {
                bds = Bounds(0_F, 0_F, Float2_t(r3.cols), Float2_t(r3.rows));
            } else {
                bds = tile.data.tiles.at(tdx);
            }
            
            for(auto it = all_objects.begin(); it != all_objects.end(); ++it)
            {
                /// check whether the top-left position is inside (instead of overlap so we avoid duplicates)
                if(bds.contains(it->pos())) {
                    /// our object is inside the current tile
                    /// lets crop it out
                    auto lines = std::make_unique<std::vector<HorizontalLine>>();
                    for(double y = it->y; y < it->y + it->height && y < image->rows; ++y)
                    {
                        lines->emplace_back(y, it->x, it->x + int64_t(it->width + 0.5) - 1);
                        
                        if(lines->back().x0 >= image->cols)
                        {
                            lines->back().x0 = image->cols - 1;
                            if(lines->back().x1 > lines->back().x0)
                            {
                                lines->back().x1 = lines->back().x0;
                            }
                        }
                        
                        if(lines->back().x1 >= image->cols)
                        {
                            lines->back().x1 = image->cols - 1;
                        }
                    }
                    
                    const uint8_t flags =
                        (mode == meta_encoding_t::rgb8 ? pv::Blob::flag(pv::Blob::Flags::is_rgb) : 0)
                        | (mode == meta_encoding_t::r3g3b2 ? pv::Blob::flag(pv::Blob::Flags::is_r3g3b2) : 0)
                        | (mode == meta_encoding_t::binary ? pv::Blob::flag(pv::Blob::Flags::is_binary) : 0);
                    
                    if(detect_threshold > 0
                       && mode != meta_encoding_t::binary)
                    {
                        pv::Blob blob(std::move(lines), flags);
                        /// TODO: implement some version of RawProcessing here
                        blob.set_pixels(blob.calculate_pixels(input_format, output_format, r3));
                        
                        /*if(filtered.empty()) {
                            auto [pos, img] = ptr->color_image();
                            auto mat = img->get();
                            tf::imshow("object", mat);
                        }*/

                        auto ptr = blob.threshold(detect_threshold, data()._background.value());
                        if(not ptr->empty())
                            filtered.emplace_back(std::move(ptr->steal_lines()), std::move(ptr->pixels()));
                        
                    } else {
                        /*if(filtered.empty()) {
                            blob.set_pixels(*pixels);
                            auto [pos, img] = blob.color_image();
                            auto mat = img->get();
                            tf::imshow("object", mat);
                        }*/
                        
                        if(not lines->empty()) {
                            auto pixels = pv::Blob::calculate_pixels(input_format, output_format, *lines, r3, std::nullopt);
                            filtered.emplace_back(std::move(lines), std::move(pixels));
                        }
                    }
                }
            }
        }
        
        tile.data.frame.set_encoding(mode);
        
        for (auto &&b: filtered) {
            if(b.lines->size() < UINT16_MAX) {
                /// TODO: Maybe we need to add a potential offset here?
                if(b.lines->size() < UINT16_MAX)
                    tile.data.frame.add_object(std::move(b));
                else
                    FormatWarning("Lots of lines!");
            }
            else
                Print("Probably a lot of noise with ",b.lines->size()," lines!");
        }
        
        filtered.clear();
        
        tile.promise->set_value(std::move(tile.data));
        tile.promise = nullptr;
        
        try {
            if(tile.callback)
                tile.callback();
            
        } catch(...) {
            FormatExcept("Exception for tile ", i," in package of ", tiled.size(), " TileImages.");
        }
        
        tile.images.clear();
        
        ++i;
    }
    
    if(not tiled.empty()) {
        data().add_time_sample(double(tiled.size()) / timer.elapsed());
    }
}

std::expected<PrecomputedDetectionCache, std::string> PrecomputedDetection::Data::preload_file() noexcept {
    if(not _filename.has_value())
        return std::unexpected("No filename has been set for precomputed detection. Please set the `detect_precomputed_file` parameter.");
    
    try {
        auto resolved = _filename->resolve_if();
        return PrecomputedDetectionCache(resolved);
        
    } catch(const std::exception& ex) {
        return std::unexpected("Was not able to load any detection cache files from "+Meta::toStr(_filename)+": "+ex.what());
    }
}


}
