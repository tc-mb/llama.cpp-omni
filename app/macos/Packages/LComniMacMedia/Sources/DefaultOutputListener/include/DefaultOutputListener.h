#pragma once

#include <CoreAudio/CoreAudio.h>

typedef struct LComniDefaultOutputListener LComniDefaultOutputListener;
typedef struct LComniAudioObjectListener LComniAudioObjectListener;

OSStatus LComniAddDefaultOutputListener(
    void (^_Nonnull notify)(void), LComniDefaultOutputListener *_Nullable *_Nonnull listener);

void LComniRemoveDefaultOutputListener(LComniDefaultOutputListener *_Nonnull listener);

OSStatus LComniAddAudioObjectListener(
    AudioObjectID objectID,
    AudioObjectPropertySelector selector,
    AudioObjectPropertyScope scope,
    AudioObjectPropertyElement element,
    void (^_Nonnull notify)(void),
    LComniAudioObjectListener *_Nullable *_Nonnull listener);

void LComniRemoveAudioObjectListener(LComniAudioObjectListener *_Nonnull listener);
