// The product mark: two tracks on one time axis, you above and the model below.
//
// The coordinates are the ones LComni draws (app/ios/LComni/Shared/BrandMark.swift),
// lifted into a 24-unit box so both clients show the same figure. Five bars per
// track, 2 units wide, butt caps: an oscilloscope trace, not a sound-wave blob.

const UPPER = [[4, 9], [8, 6], [12, 3.5], [16, 7.5], [20, 9.5]];
const LOWER = [[4, 15], [8, 16.5], [12, 16], [16, 20.5], [20, 17]];

const TOP = 10.5;
const BOTTOM = 13.5;

const track = (points, from) => points.map(([x, y]) => `M${x} ${from}V${y}`).join('');

/** Returns the mark as markup, sized in CSS pixels. */
export function brandMark(size = 20) {
  return `<svg class="brand" width="${size}" height="${size}" viewBox="0 0 24 24"
    aria-hidden="true" focusable="false">
    <path class="u" d="${track(UPPER, TOP)}"/>
    <path class="l" d="${track(LOWER, BOTTOM)}"/>
  </svg>`;
}
