#pragma once

// Pipeline version, resolved once at omni_init from the loaded model files.

namespace omni {

enum class OmniVersion {
    Auto,  // request-only value: resolve from what the loaded models declare
    O45,
    O5,
};

inline const char * omni_version_name(OmniVersion v) {
    switch (v) {
        case OmniVersion::Auto: return "auto";
        case OmniVersion::O45:  return "MiniCPM-o-4.5";
        case OmniVersion::O5:   return "MiniCPM-o-5_5";
    }
    return "unknown";
}

} // namespace omni
