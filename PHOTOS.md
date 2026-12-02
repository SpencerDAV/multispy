# MultiSpy — Shooting photos for a solve

![The four rules at a glance: walk an arc, overlap and share points, edges on two axes, one lens with no zoom](doc-images/photo-guide.svg)

How you take the photos sets the ceiling on what MultiSpy can solve. No amount
of careful clicking afterwards raises that ceiling. Every guideline below serves
one of three things the solve needs:

1. **Parallel edges in every photo**, which give each camera its rotation and
   focal length.
2. **The same features in several photos**, which tie the cameras together.
3. **Sideways movement between photos**, which gives depth.

Most failed captures miss the third, and nothing in the solve report will warn
you about it.

---

## The short version

| Do | Don't |
|----|-------|
| Step sideways between every shot | Turn on the spot, or walk straight toward the subject |
| Move at least 1/10 of the distance to the subject per step | Shoot a burst from one place |
| Share 4+ clickable features with a neighbouring photo | Leave a photo, or a group of photos, sharing nothing with the rest |
| Mark unique features: labels, bolts, cable entries, corners | Rely on the 7th identical hole in a perforated strut |
| Get long straight edges on two axes in every frame | Take close-ups of a plain panel |
| Shoot corner-on to the main walls or faces | Shoot a facade dead square |
| Use one camera, one lens, one zoom | Pinch-zoom, or let the phone switch lenses |
| Import the original files, with EXIF intact | Crop, resize, or send them through a messaging app |
| Tape-measure one long distance in the scene | Hope the scale comes out right |

5–15 photos is the usual range.

---

## 1. Move sideways, don't just turn

Turning the camera tells MultiSpy which way it points, and nothing about where
it is. A set shot while turning on one spot is a panorama. Every photo agrees on
direction, and none of them can measure depth. Walking straight toward the
subject is nearly as bad, because the features barely shift against each other.

**Walk in an arc around the subject and keep it roughly centred.** Between
neighbouring shots, step sideways by at least a tenth of your distance to the
subject. A fifth is better:

| Distance to subject | Minimum step | Better |
|---|---|---|
| 2 m | 0.2 m | 0.4 m |
| 5 m | 0.5 m | 1 m |
| 10 m | 1 m | 2 m |

A tenth of the distance is about 6° between the two rays to a point, and a fifth
is about 11°. MultiSpy's automatic tie-point harvester refuses anything under 5°.
The solve itself does no such check. It will accept a near-panorama and print a
clean sub-pixel RMS beside it.

> In one factory capture the photographer stood more or less still. The scene
> was 48–72× deeper than the distance the camera moved, so the rays met at
> about 2°. The solve reported half a pixel of error. What it had actually
> determined was a sliver of scene about 70 times longer than it was wide, and
> marking more tie points never fixed that.

**Corners and turns.** Where you have to change direction, take several photos
through the turn and keep stepping as you go. Don't pivot once and carry on. A
fast turn on the spot is where a capture breaks into pieces that can't be
joined again.

**From video.** Pick frames by how far the camera moved, not at a fixed time
interval. Consecutive frames from a pan are pure rotation.

---

## 2. Overlap means shared features, chained together

You mark tie points by hand, so overlap is counted in features you can click in
both photos, not in percent of frame.

- **Each photo should share at least 4 identifiable features with at least one
  other photo.** Two is the hard floor, and it leaves no way to spot a
  mis-click.
- **Aim for 8–12 tie points across the set, each visible in 3 or more photos.**
  In practice, neighbouring shots should overlap by about 60% of the frame, with
  a viewpoint change of 10–20° between them.
- **Everything has to chain.** Every photo needs a path of shared points to
  every other photo. Groups that share no points solve as separate,
  unconnected pieces, and nothing you do in the software afterwards joins them.
  Before you leave the site, check that the photos at both ends of the arc
  actually share something with the middle.

**Choose features that are unique in the scene:** a label, a cable gland, a
weld scar, the corner of a distinctive object. Rows of identical hardware, such
as perforated strut, repeated brackets, or ceiling grid, are where marks go
wrong: the same feature gets clicked one hole or one unit over. On one real set,
two such mis-clicks changed a camera's baseline by a factor of 9, and the
reprojection RMS didn't move.

---

## 3. Every photo needs long edges on two axes

MultiSpy can't place a photo from tie points alone. Each photo gets its rotation
from control lines: **at least 2 lines on each of at least 2 axes**, such as
verticals plus one horizontal direction. A photo without them is never placed,
however many tie points it carries.

- **Frame for long, straight edges in two directions.** Vanishing-point accuracy
  comes from the length of the lines you can draw. Edges that span most of the
  frame are good. A scene whose verticals are only 200 px tall will not give a
  focal length.
- **Shoot corner-on, not square-on.** Facing a wall dead square puts its
  horizontal vanishing point at infinity, and the focal length can no longer be
  measured. Stand so the main faces sit at roughly 30–60° to the camera, so that
  both horizontal directions visibly converge.
- **Any two axes are enough.** If one direction runs straight down the lens and
  can't be drawn, the other two are fine.
- **Tilt a little.** Some up or down tilt makes the verticals converge, which
  gives the vertical axis its own vanishing point to measure.

---

## 4. One camera, one lens, one zoom

Photos from the same camera at the same zoom share one focal length, and
MultiSpy refines it from all of them at once. That sharing is where most of the
accuracy comes from.

- **Phones:** choose one lens (usually 1×) and stay on it. Pinch-zooming is a
  crop, and a crop changes the focal length. Many phones also switch lenses on
  their own when you get close or the light drops, so watch for it.
- **Interchangeable lenses:** use a prime lens, or tape the zoom ring. Turn off
  digital zoom.
- **Portrait and landscape can be mixed** in one set, and that is handled.
- **Mixed cameras still work.** Put each camera in its own camera group. Each
  group then needs enough photos of its own to pin down its focal length, so
  don't bring in a second camera for one or two shots.
- **Prefer a moderate wide angle,** about 24–50 mm full-frame equivalent. A long
  lens flattens perspective until the vanishing points drift off to infinity.
  Fisheye-style lenses bend the very edges you trace. The phone ultra-wides
  tested so far come out of the camera already corrected and work fine.

---

## 5. Keep the original files

- **Import straight from the camera or phone.** EXIF records the lens and focal
  length, which MultiSpy uses to group photos by camera and to take a first
  guess at the focal. Messaging apps, screenshots and many cloud "optimised"
  copies strip it.
- **Don't crop, resize, or straighten in an editor.** The EXIF focal describes
  the full frame. On an edited photo it is simply wrong, and a wrong focal
  locked in looks just like a bad solve.
- **Shoot in the sensor's native shape where you can** (4:3 on most phones).
  The 16:9 and full-screen modes are crops. MultiSpy corrects for the common
  ones, but native shots give it one less thing to guess.

---

## 6. Sharp edges, readable corners

A click can only be as accurate as the edge or corner under it.

- Avoid motion blur. Brace the camera, or let it pick a faster shutter.
- Light the corners you plan to mark. A tie point lost in shadow is a tie point
  you will guess at.
- Shoot the whole set at once, without moving anything in the scene between
  photos. A door, a robot arm or a cart that moves turns its features into false
  tie points.

---

## 7. Bring a known scale

Without one, the solve comes out in arbitrary units.

- **Tape-measure one long distance** between two features you will mark as tie
  points: the longer the better, ideally spanning most of the scene. One
  measured distance is worth more than any amount of extra marking.
- **Or include a known object,** something you have a CAD model or exact
  dimensions for. See [Tutorial 2](TUTORIAL.md#tutorial-2-solving-a-camera-array).

---

## Before you leave the site

- Did I step sideways between every shot, by at least a tenth of the distance?
- Does every photo share 4+ clickable, unique features with another photo?
- Does a chain of shared features run from the first photo to the last?
- Are there long edges on two axes in every frame?
- Same lens and zoom throughout, with no digital zoom?
- Did I measure one long distance, or include a known object?

Once you have the photos, start with the [Tutorial](TUTORIAL.md).
