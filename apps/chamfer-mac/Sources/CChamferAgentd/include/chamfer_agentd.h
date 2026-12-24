#ifndef CHAMFER_AGENTD_H
#define CHAMFER_AGENTD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Starts the embedded Rust chamfer-agentd runtime in-process on a background thread.
 * Pass NULL for config_path_cstr to use ~/.config/chamfer/agent.toml.
 * Writes the bound loopback port into out_port and returns 0 on success.
 */
int32_t chamfer_agentd_start_embedded(const char *config_path_cstr, uint16_t *out_port);

/**
 * Gracefully shuts down the embedded Rust chamfer-agentd server.
 */
void chamfer_agentd_stop_embedded(void);

#ifdef __cplusplus
}
#endif

#endif /* CHAMFER_AGENTD_H */
