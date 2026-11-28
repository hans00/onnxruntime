// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#pragma once

#include <napi.h>

#include <string>
#include <vector>

namespace Ort {
struct SessionOptions;
}

// What parsing the session options found out about the session beyond the native SessionOptions.
struct ParsedSessionOptions {
  // Set if a requested execution provider has device state shared across sessions, so that all work on the session
  // has to hold the DeviceLock.
  bool requiresDeviceSerialization{false};
  // EP names of the plugin execution providers the session uses.
  std::vector<std::string> pluginEpNames;
};

// parse a Javascript session options object and fill the native SessionOptions object.
void ParseSessionOptions(const Napi::Object options, Ort::SessionOptions& sessionOptions, ParsedSessionOptions& parsed,
                         std::vector<std::vector<char>>* externalDataBuffers = nullptr);

// parse a Javascript session options object and prepare the preferred output locations.
void ParsePreferredOutputLocations(const Napi::Object options, const std::vector<std::string>& outputNames, std::vector<int>& preferredOutputLocations);