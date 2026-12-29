# Playing Earth Online

Earth Online is San Francisco built from open data: every street, building
footprint, hill and shoreline. You can walk it, drive it and fly over it.
It is in early development, so many systems are first versions and some
content is missing.

This guide is for the downloadable builds on the
[Releases page](https://github.com/duolahypercho/earthonline/releases). To
build from source instead, see the [README](../README.md#quick-start).

## What you need

- **Windows** 10 or 11, 64-bit, with a GPU that supports DirectX 12 or
  Vulkan.
- **macOS** on Apple silicon (M1 or later).
- **Linux**, 64-bit, with a Vulkan driver, and Ubuntu 24.04's C library
  or newer.
- **Memory.** 16 GB is comfortable; the game used about 7 GB on a first
  start on an Apple silicon Mac.
- **Disk space.** The macOS archive is about 530 MB and expands to 1 GB.
  On first start the game saves prepared models, tiles and textures in
  `native/cache/`, which grew to about 7 GB in an Apple silicon playtest.
  Allow another 865 MB for the optional vehicle playtest.

## Start the game

1. Download the zip for your computer and unzip it anywhere you can write
   to, for example your Downloads folder. Keep the folder as it is: the
   program reads the `public/` and `native/` folders beside it.
2. Start it:
   - **Windows:** double-click `play.bat`. If Windows shows "Windows
     protected your PC", choose **More info**, then **Run anyway**. The
     build is not code-signed.
   - **macOS:** double-click `play.command`. The build is not signed by
     Apple, so the first time macOS says it cannot verify the program.
     Choose **Done**, then open **System Settings > Privacy & Security**,
     scroll down to the message about `play.command`, choose
     **Open Anyway**, and confirm. Once it is open, the script clears the
     download flag from the game's two programs, `eo-app` and `eo-server`,
     so macOS does not stop them as well. To do all of this from Terminal
     instead:

     ```sh
     cd ~/Downloads/EarthOnline-*-macos-arm64
     xattr -dr com.apple.quarantine .
     ./play.command
     ```

   - **Linux:** run `./play.sh` from a terminal in the folder.
3. Wait for the first start. The window opens after about 15 seconds, and the
   terminal prints what it is preparing while the buildings fill in, which
   took about 4 minutes in the test above. Later starts read the saved
   files and are much quicker.

## Start the vehicle playtest

Install Python 3, then open `play-vehicles.bat` on Windows, `play-vehicles.command`
on macOS, or run `./play-vehicles.sh` on Linux from the extracted folder.
On the first run the launcher downloads joint tracks, walking styles and
two radio stations. It checks each file against its recorded
size and SHA-256 and stores it in `external/` beside the game. Run the same
launcher again to resume an interrupted installation. Verified files work
offline. The regular `play` launcher starts the game directly.

Visible drivers and riders require separately installed, verified MetaHuman
packs. The game can still be driven without those packs.

You start on foot beside a bicycle and a car. Press **F** beside the one you
want to enter. To start at the marina, pass `--drive-boat` to the vehicle
launcher. For example, run `./play-vehicles.command --drive-boat` on macOS.
Pass `--bicycle-color blue` to choose a frame color at the street start.
Use `--dry-run` to see the download size or `--install-only` to prepare the
packs without starting the game.

## Controls

On foot and driving:

| Input | On foot | Driving |
| --- | --- | --- |
| Click the window | Capture the mouse | Capture the mouse |
| Mouse | Look | Look |
| W A S D | Move | W drives forward, hold S to brake and then reverse near a stop, A/D steer |
| R | Sleep when beside the bed | |
| Shift | Run; hold it going straight ahead to sprint | |
| C or Ctrl | Crouch | Look behind (C) |
| Space | Jump | Handbrake |
| M | | Cycle radio stations |
| F | Enter a nearby car, board a boat or mount the bicycle | Get out, leave the helm or dismount |
| V | Place a new car ahead | |
| L | Lie down and cycle lounging poses (back, elbow, stomach, seated, stand) | |
| 1 – 8, 0 | Emotes and lounging poses (1–4 wave/point/crouch/selfie, 5–8 lounge, 0 stand) | |
| O | Fly mode | Fly mode |
| Esc | Release the mouse; press again to quit | |

Hold W or S to change direction. The car brakes first, then moves in the
requested direction near a stop. Hold W and S together to keep braking.
The window title shows the frame rate, the mode and the speed.

The car radio plays Bay Jazz and Sunset Circuit. Press M while driving to
cycle through the stations and Off. Each station keeps its place when you
switch away, so tuning back in joins the music in progress. The Radio slider
under Settings → Audio adjusts the music. The vehicle launcher installs both
stations. To install just the music from the game folder or a source
checkout, run `python3 scripts/setup-assets.py --only radio` (`py -3` in
place of `python3` on Windows).

**Fly mode** (O) lets you look around the city from anywhere. A free camera
leaves your character where they stand and flies through anything while the
city keeps moving around it. Mouse to look, W A S D to fly, E or Space up, Q
down, Shift faster, Ctrl slower, the mouse wheel to set the cruising speed.
`[` `]`, `\` and K still change the time and the weather. O or Esc brings you
back to your character.

**Teleport** (T, in fly mode) puts your character on whatever is straight
below the camera (a street, a roof, a hill, or the sea, where you swim) and
ends fly mode there. Your cars stay where you left them; press V for a new one.
If there is nowhere to stand (inside a building, a steep roof), the window
title says why and you keep flying.

**Teleport from the map.** Press Esc for the pause menu; the map opens.
Click a spot to drop a pin, then press **Teleport here** on its card, or
double-click a spot to go at once. You arrive on the nearest street or path
(within 40 m), or right at the pin on open ground or in the sea, and the game
resumes. Dragging still moves the map and the wheel still zooms.

## Drive a boat

In local play, approach a motor yacht, fishing boat, or personal watercraft
from the dock or water and press **F** to board. **W** applies forward thrust,
**S** slows the boat and backs it up, and **A/D** steer. Release the keys to
coast. Slow down and press **F** to step onto a nearby dock or get into the
water. Disembark before saving a physics location with F8.

Start at a motor yacht's helm with `./eo-app --play --drive-boat`. Use **S**
to back out of a bow-in berth before turning into open water.

Use `./eo-app --play --drive-boat --boat-interiors` to try the walkable
boats. Press **F** to leave the helm and stand on the flybridge. Walk with
**WASD**, look with the mouse, and hold **C** or **Ctrl** through the low
parts of the companionways. With this option, **F** at a boarding point
takes you onto the deck. **F** near the controls takes the helm, and **F**
at an access point lets you disembark at low speed. The personal watercraft
boards directly from its aft step into the riding position. Both sailing yachts
have an auxiliary diesel. Walk down the aft cockpit steps and press **F** at
the pedestal wheel to motor out with the sails furled.

## Enter vehicles and see the driver

Start local play with `--vehicle-entry --vehicle-occupants`. Press **V** to
place a car nearby. Walk up to it and press **F**. Your character walks to
the driver's door, opens it and settles into the seat. Stop and press **F**
to get out. Leave enough space for the door and the person beside it.

At the marina, **F** at a boarding point takes you onto the deck. Walk to
the wheel with **WASD** and press **F** to take it. Use `--drive-boat` to
start at the yacht's helm. **F** lets you step away and try boarding again.
With occupants enabled, your avatar stays at the controls. With `--npc-life`,
you can also follow the same resident from the street into their car.

## Ride a bicycle

Start with `./eo-app --play --ride-bicycle --bicycle-color red`. The bicycle
stands beside you. **F** mounts, **W** pedals, **S** brakes and **A/D**
steer. Release **W** to coast. Slow to a stop and press **F** to put a
foot down and dismount. Frame colors include teal, red, blue, ivory and
gold. A quoted hex color such as `'#8044bc'` also works.

## Other ways to start

Run the program from a terminal in the game's folder (`eo-app.exe` on
Windows):

| Command | What |
| --- | --- |
| `./eo-app --play` | Walk and drive (what the launchers start) |
| `./eo-app` | Fly over the city. Hold the right mouse button to look, W A S D to move, Q and E for down and up, Shift and Ctrl for faster and slower |
| `./eo-app --ui` | Fly over the city with the title screen, settings, map and pause menu |
| `./eo-app --play --beaver-house` | Start outside a furnished house at 21 Beaver Street. Press E at the door handle to open it |

Anything after the launcher's name is passed on as well, for example
`./play.command --beaver-house`.

To play together on one network, one person starts the server and everyone
connects to it:

```sh
./eo-server --bind 0.0.0.0:47800
./eo-app --connect <server address>:47800 --name <your name>
```

The server's port, 47800 by default, must be reachable from the other
computers.

Settings changed in `--ui` are saved in `%APPDATA%\Earth Online\settings.json`
on Windows and in `~/.config/earth-online/settings.json` on macOS and Linux.

## If something goes wrong

- **"could not find public/data/sf/sf-city.json.gz"**: the program was moved
  out of its folder, or the zip was not fully extracted. Start it from the
  unzipped folder, next to `public/` and `native/`.
- **No window, or a graphics error**: update your graphics driver. The game
  needs DirectX 12 or Vulkan on Windows, Metal on macOS and Vulkan on Linux.
- **Low frame rate**: the game is tuned on desktop GPUs, and on Macs it often
  runs below 60 frames a second. `./eo-app --play --quality low` lowers the
  detail.
- **Out of disk space on the first start**: free a few gigabytes and start
  again. The files saved so far are kept.
- **Missing rider or empty seats.** Visible occupants require the private
  MetaHuman character packs.
- **Silent radio.** Open the vehicle launcher
  from the extracted game folder and let it finish installing the packs.
  The final table lists any files that still need attention.
- **Missing city sounds, scanned surfaces or far-shore relief.** The
  bundled `scripts/setup-assets.py --help` lists the other optional sets.
  The `audio` set supplies the city's sounds. Some street lamps, signals and
  benches use separately distributed models and can appear as grey boxes.

To report a problem, open an issue on the
[project's GitHub page](https://github.com/duolahypercho/earthonline/issues).
Include what the terminal printed and your operating system and GPU.

## Licences

Earth Online's independent code is Apache-2.0 licensed. Its adapted Nanite,
foliage assembly, Lumen, PCG grammar and MetaHuman code uses the Unreal Engine
EULA as explained in the renderer, building grammar and agent licence maps
included with the game.
The OpenStreetMap-derived files are © OpenStreetMap contributors under the Open Database License 1.0,
and the other data, models, textures and fonts keep their own terms.
`README.md`, `LICENSE`, `NOTICE`, `LICENSES/` and `THIRD_PARTY_NOTICES.md` in this
folder list them, and each data file in `public/data/sf/` has a `NOTICE`
beside it.
