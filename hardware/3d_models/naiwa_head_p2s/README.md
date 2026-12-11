# Naiwa head - 3D print set for Bambu Lab P2S (256 x 256 x 256 mm)
Units: millimetres. Not yet test-sliced or printed.

parts/     one STL per part, in assembled orientation
plates/    four 3MF files with the parts already rotated and placed for printing
naiwa_head_shell.stl            the whole hollow head as one mesh (335 x 314 x 208 mm)
naiwa_head_color_reference.glb  the shell with the character's colours, as a painting guide

## Parts
face        137 x 304 x 204 mm  ~195 g  whole face: both eyes and the mouth, no seam
front        87 x 305 x 187 mm  ~116 g  faces the robot's front, has the camera opening
left        110 x 153 x 208 mm   ~91 g  middle section, left half
right       110 x 162 x 208 mm   ~96 g  middle section, right half
base_left   182 x 150 x  49 mm   ~82 g  rim + half cross-bar + half mast sleeve + bolt ears
base_right  195 x 160 x  49 mm   ~85 g  mirror of base_left
test_ring   8 mm tall, two halves        print this FIRST to check the fit on the mast

## Plates
plate1  face (rotated 45 deg, on the bed diagonal) + test_ring   ~208 g, 204 mm tall
plate2  front (rotated 45 deg, on the bed diagonal)              ~116 g, 187 mm tall
plate3  left + right, lying on their flat cut faces              ~188 g, 110 mm tall
plate4  base_left + base_right, flipped so the flat side is down ~167 g,  49 mm tall
If the slicer re-arranges the parts on import, place them by hand as in naiwa_head_plates.png.

## Slicing notes
- face and front: enable supports (tree). The roof near the cut edge overhangs.
- left and right: add a brim. They stand on an edge only 1-2 mm wide. No supports needed.
- face sits 4 mm from the bed edge. If the slicer says it is outside the printable area,
  raise BED_MARGIN at the top of naiwa_head_real.py and regenerate.
- Wall is about 1.2-1.9 mm (3 perimeters with a 0.4 mm nozzle).

## Assembly
1. Print test_ring and close the two halves around the top of the yellow mast.
   The sleeve opening is 81.2 mm square (mast measured as about 80 mm from a photo).
   If it does not fit, change MAST / MAST_GAP in naiwa_head_real.py and regenerate.
2. Glue face, left, right and front together (butt joints; CA glue, reinforce inside with tape).
3. Glue the rims of base_left and base_right inside the lower edge of the shell,
   or keep them separate and glue after fitting.
4. Lower the head over the IMU stick and camera, close the two base halves around the mast
   (sleeve grips the top 30 mm) and clamp with two M4 x 20 bolts and nuts through the ears.

## Estimated, not measured - check before printing
- camera width (180 mm allowed)
- tablet position (cut-out assumes its front is 90 mm behind the mast centre, top 35 mm above the mast top)
- mast width in the left-right direction (assumed square, 80 mm)
- whether anything sticks out of the mast sides in the top 30 mm (screws, tabs, cables)
- arm clearance has not been checked

## Files and source availability

The renamed print plates are:

- [plate_01_face_and_test_ring.3mf](plates/plate_01_face_and_test_ring.3mf) (original name: `plate1_face+test_ring.3mf`).
- [plate_02_front.3mf](plates/plate_02_front.3mf) (original name: `plate2_front.3mf`).
- [plate_03_left_and_right.3mf](plates/plate_03_left_and_right.3mf) (original name: `plate3_left+right.3mf`).
- [plate_04_base_left_and_right.3mf](plates/plate_04_base_left_and_right.3mf) (original name: `plate4_base_left+base_right.3mf`).

The generator `naiwa_head_real.py` referenced above was not supplied.
The dimensions, masses, clearances and fit assumptions above come from the
original notes and have not been independently verified. Retain the test-ring
fit check and confirm the printer profile before manufacturing.
