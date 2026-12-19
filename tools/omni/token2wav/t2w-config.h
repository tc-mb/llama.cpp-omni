#pragma once

namespace omni {
namespace flow {
enum class T2WVersion { O45, O5 };

struct T2WConfig {
    T2WVersion version = T2WVersion::O45;
    int n_timesteps = 10;
    float temperature = 1.0f;

    static T2WConfig deployment_defaults(T2WVersion version = T2WVersion::O45) {
        T2WConfig config;
        config.version = version;
        config.n_timesteps = version == T2WVersion::O45 ? 5 : 10;
        return config;
    }
};
} // namespace flow
} // namespace omni
