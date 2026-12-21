#pragma once

#include <CoreAudio/CoreAudio.h>

typedef struct SidelampDefaultOutputListener SidelampDefaultOutputListener;
typedef struct SidelampAudioObjectListener SidelampAudioObjectListener;

OSStatus SidelampAddDefaultOutputListener(
    void (^_Nonnull notify)(void), SidelampDefaultOutputListener *_Nullable *_Nonnull listener);

void SidelampRemoveDefaultOutputListener(SidelampDefaultOutputListener *_Nonnull listener);

OSStatus SidelampAddAudioObjectListener(
    AudioObjectID objectID,
    AudioObjectPropertySelector selector,
    AudioObjectPropertyScope scope,
    AudioObjectPropertyElement element,
    void (^_Nonnull notify)(void),
    SidelampAudioObjectListener *_Nullable *_Nonnull listener);

void SidelampRemoveAudioObjectListener(SidelampAudioObjectListener *_Nonnull listener);
