// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "plugin_ep_helper.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <mutex>
#include <unordered_map>

#include "common.h"
#include "ort_singleton_data.h"

namespace {

struct PluginEpAlias {
  const char* alias;
  const char* epName;
  // library file name, resolved by the platform's library search path
  const char* defaultLibrary;
};

#if defined(_WIN32)
#define ORT_PLUGIN_LIB(base) base ".dll"
#elif defined(__APPLE__)
#define ORT_PLUGIN_LIB(base) "lib" base ".dylib"
#else
#define ORT_PLUGIN_LIB(base) "lib" base ".so"
#endif

constexpr PluginEpAlias PLUGIN_EP_ALIASES[] = {
    {"qnn", "QNNExecutionProvider", ORT_PLUGIN_LIB("onnxruntime_providers_qnn")},
    {"neuropilot", "NeuroPilotExecutionProvider", ORT_PLUGIN_LIB("onnxruntime_providers_neuropilot")},
};

const PluginEpAlias* FindAlias(const std::string& name) {
  for (const auto& alias : PLUGIN_EP_ALIASES) {
    if (name == alias.alias || name == alias.epName) {
      return &alias;
    }
  }
  return nullptr;
}

std::mutex registry_mutex;
// registration name -> library path
std::unordered_map<std::string, std::string> registered_libraries;

Ort::Env& GetEnv(Napi::Env env) {
  auto* ortObjects = OrtSingletonData::GetOrtObjects();
  ORT_NAPI_THROW_ERROR_IF(ortObjects == nullptr, env, "ONNX Runtime is not initialized.");
  return ortObjects->env;
}

bool HasEpDevices(Ort::Env& ortEnv, const std::string& epName) {
  for (const auto& device : ortEnv.GetEpDevices()) {
    if (epName == device.EpName()) {
      return true;
    }
  }
  return false;
}

std::string ToSnakeCase(const std::string& key) {
  std::string out;
  out.reserve(key.size() + 8);
  for (char c : key) {
    if (std::isupper(static_cast<unsigned char>(c))) {
      out += '_';
      out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    } else {
      out += c;
    }
  }
  return out;
}

const char* DeviceTypeName(OrtHardwareDeviceType type) {
  switch (type) {
    case OrtHardwareDeviceType_CPU:
      return "cpu";
    case OrtHardwareDeviceType_GPU:
      return "gpu";
    case OrtHardwareDeviceType_NPU:
      return "npu";
    default:
      return "unknown";
  }
}

bool ParseDeviceType(const std::string& value, OrtHardwareDeviceType& type) {
  if (value == "cpu") {
    type = OrtHardwareDeviceType_CPU;
  } else if (value == "gpu") {
    type = OrtHardwareDeviceType_GPU;
  } else if (value == "npu") {
    type = OrtHardwareDeviceType_NPU;
  } else {
    return false;
  }
  return true;
}

// QNN exposes a device per backend; the backend option says which one the session needs (HTP, the NPU, by default).
OrtHardwareDeviceType QnnDeviceType(const std::unordered_map<std::string, std::string>& options) {
  auto pick = [](std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (value.find("gpu") != std::string::npos) return OrtHardwareDeviceType_GPU;
    if (value.find("cpu") != std::string::npos) return OrtHardwareDeviceType_CPU;
    return OrtHardwareDeviceType_NPU;
  };
  auto it = options.find("backend_type");
  if (it != options.end()) return pick(it->second);
  it = options.find("backend_path");
  if (it != options.end()) return pick(it->second);
  return OrtHardwareDeviceType_NPU;
}

// Plugin EP options are strings named in snake_case; the JavaScript options are camelCase.
std::unordered_map<std::string, std::string> ReadOptions(Napi::Env env, const std::string& epName,
                                                         const Napi::Object* epObject) {
  std::unordered_map<std::string, std::string> options;
  if (epObject == nullptr) {
    return options;
  }
  for (const auto& entry : epObject->GetPropertyNames()) {
    Napi::Value keyValue = entry.second;
    std::string key = keyValue.As<Napi::String>().Utf8Value();
    if (key == "name" || key == "libraryPath" || key == "deviceType") {
      continue;
    }
    Napi::Value value = epObject->Get(key);
    std::string text;
    if (value.IsUndefined()) {
      continue;
    } else if (value.IsString()) {
      text = value.As<Napi::String>().Utf8Value();
    } else if (value.IsBoolean()) {
      text = value.As<Napi::Boolean>().Value() ? "1" : "0";
    } else if (value.IsNumber()) {
      double number = value.As<Napi::Number>().DoubleValue();
      text = std::floor(number) == number && std::abs(number) < 9007199254740992.0
                 ? std::to_string(static_cast<int64_t>(number))
                 : std::to_string(number);
    } else {
      ORT_NAPI_THROW_TYPEERROR(env, "Invalid argument: option '", key, "' of execution provider '", epName,
                               "' must be a string, a boolean or a number.");
    }
    std::string optionName = ToSnakeCase(key);
    // The option name of the built-in QNN EP binding.
    if (epName == "QNNExecutionProvider" && key == "enableFp16Precision") {
      optionName = "enable_htp_fp16_precision";
    }
    options[optionName] = std::move(text);
  }
  return options;
}

}  // namespace

void RegisterExecutionProviderLibraryOnce(Napi::Env env, const std::string& registrationName,
                                          const std::string& libraryPath) {
  ORT_NAPI_THROW_TYPEERROR_IF(registrationName.empty(), env, "Execution provider registration name is empty.");
  ORT_NAPI_THROW_TYPEERROR_IF(libraryPath.empty(), env, "Execution provider library path is empty.");
  auto& ortEnv = GetEnv(env);

  std::lock_guard<std::mutex> lock(registry_mutex);
  auto it = registered_libraries.find(registrationName);
  if (it != registered_libraries.end()) {
    ORT_NAPI_THROW_ERROR_IF(it->second != libraryPath, env, "Execution provider '", registrationName,
                            "' is already registered with library '", it->second, "'.");
    return;
  }
  try {
#ifdef _WIN32
    auto wide = Napi::String::New(env, libraryPath).Utf16Value();
    ortEnv.RegisterExecutionProviderLibrary(registrationName.c_str(), std::wstring{wide.begin(), wide.end()});
#else
    ortEnv.RegisterExecutionProviderLibrary(registrationName.c_str(), libraryPath);
#endif
  } catch (const std::exception& e) {
    ORT_NAPI_THROW_ERROR(env, "Failed to register execution provider library '", libraryPath, "' as '",
                         registrationName, "': ", e.what());
  }
  registered_libraries.emplace(registrationName, libraryPath);
}

bool TryAppendPluginExecutionProvider(Napi::Env env, const std::string& name, const Napi::Object* epObject,
                                      Ort::SessionOptions& sessionOptions, std::vector<std::string>& pluginEpNames) {
  auto& ortEnv = GetEnv(env);
  const PluginEpAlias* alias = FindAlias(name);
  const std::string epName = alias != nullptr ? alias->epName : name;

  std::string libraryPath;
  if (epObject != nullptr && epObject->Has("libraryPath")) {
    auto value = epObject->Get("libraryPath");
    ORT_NAPI_THROW_TYPEERROR_IF(!value.IsString(), env, "Invalid argument: libraryPath of execution provider '", name,
                                "' must be a string.");
    libraryPath = value.As<Napi::String>().Utf8Value();
  }

  if (!libraryPath.empty()) {
    RegisterExecutionProviderLibraryOnce(env, epName, libraryPath);
  } else if (!HasEpDevices(ortEnv, epName)) {
    if (alias == nullptr) {
      return false;
    }
    RegisterExecutionProviderLibraryOnce(env, epName, alias->defaultLibrary);
  }

  auto options = ReadOptions(env, epName, epObject);

  bool hasDeviceType = false;
  OrtHardwareDeviceType deviceType = OrtHardwareDeviceType_NPU;
  if (epObject != nullptr && epObject->Has("deviceType")) {
    auto value = epObject->Get("deviceType");
    ORT_NAPI_THROW_TYPEERROR_IF(!value.IsString() || !ParseDeviceType(value.As<Napi::String>().Utf8Value(), deviceType),
                                env, "Invalid argument: deviceType of execution provider '", name,
                                "' must be 'cpu', 'gpu' or 'npu'.");
    hasDeviceType = true;
  } else if (epName == "QNNExecutionProvider") {
    deviceType = QnnDeviceType(options);
    hasDeviceType = true;
  }

  std::vector<Ort::ConstEpDevice> devices;
  for (const auto& device : ortEnv.GetEpDevices()) {
    if (epName == device.EpName()) {
      devices.push_back(device);
    }
  }
  ORT_NAPI_THROW_ERROR_IF(devices.empty(), env, "Execution provider '", epName, "' has no device on this system.");

  if (!hasDeviceType) {
    // Without a preference, use the most specialized kind of device the EP offers.
    for (auto type : {OrtHardwareDeviceType_NPU, OrtHardwareDeviceType_GPU, OrtHardwareDeviceType_CPU}) {
      if (std::any_of(devices.begin(), devices.end(), [type](const auto& d) { return d.Device().Type() == type; })) {
        deviceType = type;
        break;
      }
    }
  }
  devices.erase(std::remove_if(devices.begin(), devices.end(),
                               [deviceType](const auto& d) { return d.Device().Type() != deviceType; }),
                devices.end());
  ORT_NAPI_THROW_ERROR_IF(devices.empty(), env, "Execution provider '", epName, "' has no ",
                          DeviceTypeName(deviceType), " device on this system.");

  try {
    sessionOptions.AppendExecutionProvider_V2(ortEnv, devices, options);
  } catch (const std::exception& e) {
    ORT_NAPI_THROW_ERROR(env, "Failed to append execution provider '", epName, "': ", e.what());
  }
  pluginEpNames.push_back(epName);
  return true;
}

const OrtMemoryInfo* FindHostAccessibleMemoryInfo(const std::vector<std::string>& pluginEpNames) {
  auto* ortObjects = OrtSingletonData::GetOrtObjects();
  if (ortObjects == nullptr || pluginEpNames.empty()) {
    return nullptr;
  }
  for (const auto& device : ortObjects->env.GetEpDevices()) {
    if (std::find(pluginEpNames.begin(), pluginEpNames.end(), device.EpName()) == pluginEpNames.end()) {
      continue;
    }
    const OrtMemoryInfo* info = device.GetMemoryInfo(OrtDeviceMemoryType_HOST_ACCESSIBLE);
    if (info != nullptr) {
      return info;
    }
  }
  return nullptr;
}

Napi::Value RegisterExecutionProviderLibraryBinding(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  ORT_NAPI_THROW_TYPEERROR_IF(info.Length() < 2 || !info[0].IsString() || !info[1].IsString(), env,
                              "Expect arguments: registrationName (string) and libraryPath (string).");
  RegisterExecutionProviderLibraryOnce(env, info[0].As<Napi::String>().Utf8Value(),
                                       info[1].As<Napi::String>().Utf8Value());
  return env.Undefined();
}

Napi::Value GetEpDevicesBinding(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  Napi::EscapableHandleScope scope(env);
  auto& ortEnv = GetEnv(env);

  std::vector<Ort::ConstEpDevice> devices;
  try {
    devices = ortEnv.GetEpDevices();
  } catch (const std::exception& e) {
    ORT_NAPI_THROW_ERROR(env, e.what());
  }

  auto result = Napi::Array::New(env, devices.size());
  for (uint32_t i = 0; i < devices.size(); i++) {
    const auto& device = devices[i];
    auto hardware = device.Device();
    auto obj = Napi::Object::New(env);
    obj.Set("epName", device.EpName());
    obj.Set("epVendor", device.EpVendor());
    obj.Set("deviceType", DeviceTypeName(hardware.Type()));
    obj.Set("vendor", hardware.Vendor());
    obj.Set("vendorId", hardware.VendorId());
    obj.Set("deviceId", hardware.DeviceId());
    obj.Set("hostAccessibleMemory",
            static_cast<const OrtMemoryInfo*>(device.GetMemoryInfo(OrtDeviceMemoryType_HOST_ACCESSIBLE)) != nullptr);
    result.Set(i, obj);
  }
  return scope.Escape(result);
}
