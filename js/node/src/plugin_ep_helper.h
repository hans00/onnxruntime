// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <napi.h>

#include <string>
#include <vector>

#include "onnxruntime_cxx_api.h"

/**
 * Plugin execution providers: EPs that ship as a separate library (e.g. onnxruntime-qnn, onnxruntime-ep-neuropilot)
 * and are registered with the process-wide Ort::Env through RegisterExecutionProviderLibrary(). A session selects
 * them by EP devices with SessionOptions::AppendExecutionProvider_V2().
 *
 * Registration is never undone: EP devices, and the memory infos they hand out, have to stay valid for as long as
 * any session or tensor may use them.
 */

// Registers `libraryPath` under `registrationName` unless that name is already registered. Throws if the name was
// registered with another library.
void RegisterExecutionProviderLibraryOnce(Napi::Env env, const std::string& registrationName,
                                          const std::string& libraryPath);

// Appends the plugin EP named by `name` (an alias such as 'qnn' or an EP name such as 'QNNExecutionProvider') if it
// is one, registering its library first when needed. `epObject` holds its options and may be empty.
// Returns false if `name` is not a plugin EP, and leaves `sessionOptions` unchanged.
// On success, the EP name is appended to `pluginEpNames`.
bool TryAppendPluginExecutionProvider(Napi::Env env, const std::string& name, const Napi::Object* epObject,
                                      Ort::SessionOptions& sessionOptions, std::vector<std::string>& pluginEpNames);

// Finds memory of one of the given EPs that the CPU can access directly (OrtDeviceMemoryType_HOST_ACCESSIBLE),
// e.g. QNN HTP shared memory once a session enabled 'enable_htp_shared_memory_allocator'. Returns nullptr if none.
const OrtMemoryInfo* FindHostAccessibleMemoryInfo(const std::vector<std::string>& pluginEpNames);

// [sync] registerExecutionProviderLibrary(registrationName: string, libraryPath: string): void
Napi::Value RegisterExecutionProviderLibraryBinding(const Napi::CallbackInfo& info);

// [sync] getEpDevices(): Array<{ epName, epVendor, deviceType, vendor, vendorId, deviceId, hostAccessibleMemory }>
Napi::Value GetEpDevicesBinding(const Napi::CallbackInfo& info);
