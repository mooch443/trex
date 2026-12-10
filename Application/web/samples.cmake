# Publish samples and the Recent Items seed as separate web assets.
set(sample_entries "")
function(trex_web_recent stem extension settings)
    set(entry [=[{
        "name": "/content/videos/@stem@",
        "filename": "@stem@",
        "output_dir": "/content/videos",
        "output_prefix": "",
        "created": 0,
        "modified": 0,
        "settings": {
            "source": ["/content/videos/@stem@.@extension@"],
            "settings_file": "/content/videos/@settings@"
        }
    }]=])
    string(CONFIGURE "${entry}" entry @ONLY)
    set(sample_entries "${sample_entries};${entry}" PARENT_SCOPE)
endfunction()

foreach(recording test.pv test.settings 8guppies_20s.mp4 8guppies_20s.pv 8guppies_20s.settings)
    trex_web_asset("${recordings}/${recording}" assets/videos)
endforeach()
trex_web_recent(test pv test.settings)
trex_web_recent(8guppies_20s pv 8guppies_20s.settings)

set(TREX_WEB_YOLO_SAMPLE "${recordings}/clip-0000.mp4" CACHE FILEPATH "Movie for the browser YOLO example")
if(TREX_WEB_PYTHON_ROOT AND TREX_WEB_YOLO_SAMPLE)
    if(NOT EXISTS "${TREX_WEB_YOLO_SAMPLE}" OR IS_DIRECTORY "${TREX_WEB_YOLO_SAMPLE}")
        message(FATAL_ERROR "TREX_WEB_YOLO_SAMPLE must point to an existing MP4 file")
    endif()
    trex_web_asset("${TREX_WEB_YOLO_SAMPLE}" assets/videos RENAME clip-0000.mp4)
    trex_web_asset("${recordings}/clip-0000.settings" assets/videos)
    trex_web_recent(clip-0000 mp4 clip-0000.settings)
endif()

list(FILTER sample_entries EXCLUDE REGEX "^$")
list(JOIN sample_entries ",\n" sample_entries)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/recent-samples.json"
    CONTENT "{\"modified\":0,\"entries\":[${sample_entries}]}\n")
trex_web_asset("${CMAKE_CURRENT_BINARY_DIR}/recent-samples.json" assets)
