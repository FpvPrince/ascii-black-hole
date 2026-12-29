<p align="center"><img src="assets/axiom-rite.svg" width="100%" alt="AXIOM RITE / ASCII Black Hole"></p>

# ASCII Black Hole

A black hole made of text. One terminal command swallows its own source code and collapses into a singularity.

![The code spirals into a point and a black hole is born](media/birth.gif)

Gravity bends the light here: every ray is traced around the hole, so the far side of the disk rises above the shadow. The picture is then rebuilt from 95 plain ASCII characters, each one picked to match the shape and brightness of its cell.

![Collapse, first light, view from above, low pass](media/scenes.png)

**[Watch the full video with sound](https://github.com/FpvPrince/ascii-black-hole/releases/latest)** (1080x1920, 17.6 seconds, loops)

![The camera orbits the black hole](media/orbit.gif)

## Run it in your terminal

A smaller live version. You need [Python](https://www.python.org) 3, there is nothing else to install.

```sh
git clone https://github.com/FpvPrince/ascii-black-hole.git
cd ascii-black-hole
python black_hole.py
```

Look at the disk from above:

```sh
python black_hole.py --tilt 35
```

Make the window large and the text small for a sharper picture. Press `Ctrl+C` to quit.

## Render the video

The video is rendered offline by `reel.py`, including the sound, which is synthesized from scratch. You also need [FFmpeg](https://ffmpeg.org) on your PATH.

```sh
pip install numpy scipy numba pillow
python reel.py
```

It takes about two minutes on a 12-thread CPU. The font path is set for Windows (Consolas Bold); on other systems change `FONT` at the top of `reel.py` to any monospace font.

The story, camera path and beats are the constants at the top of the same file.

**Warning:** the video has one bright white flash, at 4 seconds.

## License

[MIT](LICENSE)

---

<p align="center"><a href="https://github.com/FpvPrince">ISHARADJA</a> &nbsp; / &nbsp; <a href="https://datadiver-ru.github.io/">AXIOM RITE</a> &nbsp; / &nbsp; <a href="mailto:isharadja69@gmail.com">isharadja69@gmail.com</a></p>
