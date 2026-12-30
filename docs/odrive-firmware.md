# Putting ODrive 0.5.6 on the Makerbase XDrive 3.6 (56 V)

Works with a J-Link or an ST-Link. Nobody here has done this yet: the steps come from the documentation, the v3.6 schematic and
[one owner's report](https://github.com/odriverobotics/ODrive/issues/758) of doing it with an ST-Link on this model.

You need the official [`ODriveFirmware_v3.6-56V.elf`](https://github.com/odriverobotics/ODrive/releases/download/fw-v0.5.6/ODriveFirmware_v3.6-56V.elf)
(for a 24 V board, `ODriveFirmware_v3.6-24V.elf`, never the other way round).

## Wiring

Unplug the motors and the board's USB cable. With everything off, connect ground first. The board's connector is J2. Its order below is
from [Makerbase's v3.6 schematic](https://github.com/makerbase-motor/MKS-ODrive/tree/master/Hardware/ODrive_V3.6); go by the labels printed on the board if they differ.

| Board J2 | J-Link, 20-pin | J-Link EDU Mini, 9-pin | ST-Link |
| --- | --- | --- | --- |
| 4, GND | 4 | 3 or 5 | GND |
| 2, 3.3 V | 1 (VTref: it only measures) | 1 (VTref) | leave off: many ST-Links supply 3.3 V here |
| 5, SWDIO | 7 | 2 | SWDIO |
| 3, SWCLK | 9 | 4 | SWCLK |
| 6, reset | 15 (optional) | 10 (optional) | leave off |
| 1, 5 V | leave off | leave off | leave off |

A J-Link needs the 3.3 V wire, or it thinks there's no board. Then power the board through its main input at 12 to 24 V, from a
supply with a current limit if possible. USB alone doesn't power it. Don't power it from the programmer as well.

## With a J-Link

`JLinkExe` (`JLink.exe` on Windows) comes with SEGGER's free J-Link software.

    JLinkExe -device STM32F405RG -if SWD -speed 1000 -autoconnect 1

If it says the chip is **secured** and offers to unlock it, answer no at first: unlocking usually erases the original firmware. Without a backup,
the way back is the firmware [Makerbase publishes](https://github.com/makerbase-motor/MKS-ODrive/tree/master/Firmware/ODrive_V3.6).

1. **Look and back up.** The first line should show about 3.3 V.

       st
       h
       mem8 0x1FFF7800 10
       savebin odrive-original.bin 0x08000000 0x100000
       savebin odrive-otp.bin 0x1FFF7800 0x210

   Check that the first file is 1,048,576 bytes and isn't all `FF`. Keep both.

2. **Read the 16 bytes from `mem8`.** They say if the official firmware will start:

   | Bytes | Use |
   | --- | --- |
   | The first is `FF` | The official file |
   | The 4th to 6th are `03 06 38` (v3.6, 56 V) | The official file |
   | Anything else | The official one stops at startup on purpose. Build `v3.6-56V` from [this adapted version](https://github.com/artapo/ODrive-0.5.6_MKS), not `MKS-S` |

3. **Erase and write.** This also erases the saved settings, so the motors must be set up again.

       erase
       loadfile ODriveFirmware_v3.6-56V.elf
       r
       g
       q

4. **Check.** Switch off, remove the programmer, switch on, plug in USB, and run `odrivetool`. `odrv0.fw_version_minor` should be 5 and
   `odrv0.fw_version_revision` 6. Then follow [AhaRobot's ODrive settings](https://aharobot.readthedocs.io/en/latest/flashing_firmware.html), with the wheels off the ground.

**To go back:** `erase`, then `loadfile odrive-original.bin 0x08000000`.

## With an ST-Link, or a J-Link that SEGGER's software refuses

Some cheap J-Link copies are rejected by SEGGER's current software. OpenOCD may still work with them.

    P="-f interface/stlink.cfg"                                    # ST-Link
    P="-f interface/jlink.cfg -c 'transport select swd'"           # J-Link
    eval openocd $P -f target/stm32f4x.cfg -c init -c "'reset halt'" -c "'mdb 0x1FFF7800 16'" \
        -c "'dump_image odrive-original.bin 0x08000000 0x100000'" -c exit
    eval openocd $P -f target/stm32f4x.cfg -c init -c "'reset halt'" -c "'stm32f2x mass_erase 0'" \
        -c "'program ODriveFirmware_v3.6-56V.elf verify reset exit'"

The first `openocd` line backs up and shows the 16 bytes, to be read as above. Run the second only after checking the backup.

## Which J-Links

A full J-Link, an EDU and an EDU Mini all work with this chip's type (Cortex-M4). The EDU models are for non-commercial use. The EDU Mini
has the small 9-pin connector, so it needs an adapter or fine wires. A J-Link built into a development board may only work with that
board's own chip.
