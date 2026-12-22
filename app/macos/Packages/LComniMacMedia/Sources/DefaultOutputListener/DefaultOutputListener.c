#include "DefaultOutputListener.h"
#include <Block.h>
#include <dispatch/dispatch.h>
#include <stdlib.h>

struct LComniDefaultOutputListener {
    AudioObjectPropertyListenerBlock block;
};

struct LComniAudioObjectListener {
    AudioObjectID objectID;
    AudioObjectPropertyAddress address;
    AudioObjectPropertyListenerBlock block;
};

static const AudioObjectPropertyAddress defaultOutput = {
    kAudioHardwarePropertyDefaultOutputDevice,
    kAudioObjectPropertyScopeGlobal,
    kAudioObjectPropertyElementMain,
};

OSStatus LComniAddDefaultOutputListener(
    void (^notify)(void), LComniDefaultOutputListener **listener) {
    *listener = NULL;
    LComniDefaultOutputListener *state = malloc(sizeof(*state));
    if (!state) return kAudioHardwareUnspecifiedError;

    // The HAL requires the exact same block when unregistering. Calling the two
    // APIs from Swift separately can bridge the closure to different blocks.
    state->block = Block_copy(^(UInt32 count, const AudioObjectPropertyAddress *addresses) {
        (void)count;
        (void)addresses;
        notify();
    });
    OSStatus result = AudioObjectAddPropertyListenerBlock(
        kAudioObjectSystemObject, &defaultOutput, dispatch_get_main_queue(), state->block);
    if (result != noErr) {
        Block_release(state->block);
        free(state);
        return result;
    }
    *listener = state;
    return noErr;
}

void LComniRemoveDefaultOutputListener(LComniDefaultOutputListener *listener) {
    AudioObjectRemovePropertyListenerBlock(
        kAudioObjectSystemObject, &defaultOutput, dispatch_get_main_queue(), listener->block);
    Block_release(listener->block);
    free(listener);
}

OSStatus LComniAddAudioObjectListener(
    AudioObjectID objectID,
    AudioObjectPropertySelector selector,
    AudioObjectPropertyScope scope,
    AudioObjectPropertyElement element,
    void (^notify)(void),
    LComniAudioObjectListener **listener) {
    *listener = NULL;
    LComniAudioObjectListener *state = malloc(sizeof(*state));
    if (!state) return kAudioHardwareUnspecifiedError;

    state->objectID = objectID;
    state->address = (AudioObjectPropertyAddress){selector, scope, element};
    state->block = Block_copy(^(UInt32 count, const AudioObjectPropertyAddress *addresses) {
        (void)count;
        (void)addresses;
        notify();
    });
    OSStatus result = AudioObjectAddPropertyListenerBlock(
        state->objectID, &state->address, dispatch_get_main_queue(), state->block);
    if (result != noErr) {
        Block_release(state->block);
        free(state);
        return result;
    }
    *listener = state;
    return noErr;
}

void LComniRemoveAudioObjectListener(LComniAudioObjectListener *listener) {
    AudioObjectRemovePropertyListenerBlock(
        listener->objectID, &listener->address, dispatch_get_main_queue(), listener->block);
    Block_release(listener->block);
    free(listener);
}
