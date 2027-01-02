# Amazon price check for the buying guide

Is Amazon cheaper for the parts in the [buying guide](../BUYING_GUIDE.md) (`tall_onepost`)? Amazon prices read on 2027-01-01 through SerpApi's Amazon search.
They were looked up without a login, so yours may differ a little. They leave out sales tax.

**Short answer:** buy small electrical parts and hardware there, and not the big items. The guide now uses Amazon wherever it's cheaper or about the same.
The lift slides, wheel motors, wrist cameras and stepper drivers cost more there. Swaps save roughly $80 against the other shops' listed prices, before those shops' shipping, but several prices
that the guide had guessed were too low, so its total stays about the same.

**Correction, 2027-01-01 18:30 UTC.** The first version of this check wasn't complete. It switched only nine parts, left others on the dearer shop or on a guessed price although the Amazon price was known,
and never looked up the 12 V adapter, fuses, M2 screws, USB cables or jumper wires. The adapter, for example, was still listed at $25 when Amazon had it for $18.02.

"Elsewhere" is the earlier price for the whole quantity. Shipping there is extra unless noted, and I mostly couldn't see it. The Amazon prices ship free,
some only on orders over $35.

## Cheaper on Amazon: buy these there

The [buying guide](../BUYING_GUIDE.md) uses these, with the earlier shop as the fallback.

| Part | Qty | Elsewhere | Amazon | Listing | Notes |
| --- | --- | --- | --- | --- | --- |
| StarTech USB 3.0 extension, 6 ft | 2 | $44 | **$28.58** | [the same cable](https://www.amazon.com/dp/B0037ECAQ8) |  |
| 24 V 40 A relay with socket | 2 | $24 | **$8.99** | [Gebildet, 2 pack](https://www.amazon.com/dp/B089NFSP21) | 12 AWG leads, so better than the eBay one on paper |
| 2040 profile, 600 mm | 2 | $37 | **$27.69** | [T-slot, 2 pack](https://www.amazon.com/dp/B09N3PL2P4) | Check that the slots are 6 mm wide |
| 24 to 12 V converter, 30 A | 1 | $37 | **$28.49** | [BZONE](https://www.amazon.com/dp/B08LDBJC1K) | Page states **18 to 60 V input**, which covers the battery |
| Battery switch, Blue Sea 6006 | 1 | $35 | **$27.56** | [Blue Sea 6006](https://www.amazon.com/dp/B00445KFZ2) | Sold by Amazon itself. Page says 32 V max; the battery reaches 28.8 V |
| Fuse block | 1 | $18 | **$11.98** | [6 circuits, with negative bus](https://www.amazon.com/dp/B07GBV2MHN) | 12 to 32 V, 100 A, 30 A per circuit. Two more outputs than planned, which leaves one for the computer |
| MAXI fuse holder and 40 A fuse | 1 | $14.48 | **$9.99** | [8 gauge, fuse included](https://www.amazon.com/dp/B07C46HD9L) | Check that the fuse is rated 32 V |
| 40 x 40 mm profile for the post | 1 (450 mm) | $40 | **$35.49** | [uxcell, 2 x 500 mm](https://www.amazon.com/dp/B0GCDX8GZZ) | **Not for the post:** its 1.3 mm walls let the arm sway ([check](../robot/cad/README.md#the-arms-post)). The guide now uses a $25 tube from Zoro |
| AXK2035 bearings with washers | 8 | $18 | **$13.98** | [4 sets](https://www.amazon.com/dp/B0F4X2QCFP) | Two packs |
| **Total** | | **$267** | **$193** | | |

## Found in the second pass: also on Amazon now

| Part | Elsewhere | Amazon |
| --- | --- | --- |
| 12 V, 5 A adapter | $25 Adafruit, $21.99 Walmart | [$18.02, HitLights](https://www.amazon.com/dp/B0FKN57K2Y) |
| Blade fuses, 8 | $3.12 plus shipping | [$6.59 for 60](https://www.amazon.com/dp/B0FRYF2D4V) |
| M2x6 and M2x8 screws, steps 1 and 3 | $6.18 plus shipping | [$8.99, 990-piece kit](https://www.amazon.com/dp/B0GRVH63V5) |
| M2x6 countersunk, 100 | $8 (est.) | [$6.99](https://www.amazon.com/dp/B0CG4SRSB6) |
| USB-C cables, 3 | $15 (est.) | [$4.88 each](https://www.amazon.com/dp/B085SBKFJR) |
| Jumper wires, 2 packs | $5.90 plus shipping | [$4.59 for 40](https://www.amazon.com/dp/B0BRTJQZRD) |

## About the same: Amazon saves an order

The guide uses Amazon for these too, except the servos after step 1, the battery and the brake.

| Part | Qty | Elsewhere | Amazon | Listing and notes |
| --- | --- | --- | --- | --- |
| STS3215 servo, 12 V 30 kg | 2 (step 1) | $44 plus shipping | $48.99 | [Feetech's own store, 2 pack](https://www.amazon.com/dp/B0FMXVR77Y), 1:345 gears, shipped by Amazon with 30-day returns |
| STS3215 servo, 12 V 30 kg | 25 (steps 2 to 4) | $22 each plus shipping | $23.00 each | [Stemedu, 6 pack, $137.99](https://www.amazon.com/dp/B0HSRMH2BR), 1:345 gears, cables, horns and screws. Compare with Seeed's total at checkout |
| 24 V 50 Ah battery | 1 | $268, free shipping | $259.99 | [Timeusb](https://www.amazon.com/dp/B0DC6TKLPJ): 50 A, stops charging below freezing, 5-year warranty, M8 terminals, 4.6 stars from 181. Power Queen's own battery is $335.99 on Amazon |
| MGN7 rails, 200 mm, with one MGN7C each | 4 | $72 | $68.00 | [2 pack, $34](https://www.amazon.com/dp/B085LMKM79) |
| SWB-03 brake | 2 | $66 | $65.76 | [No-brand one](https://www.amazon.com/dp/B0F8BN74TQ), with a single 1-star review. Buy from StepperOnline |
| 14 AWG silicone wire, 50 ft of each color | 1 | $34 to $43 | $34.29 | [GEARit, joined pair](https://www.amazon.com/dp/B0B748C3PB) |
| 8 AWG battery cables, 5/16 and 3/8 in lugs | 1 pair | $19 | $18.83 | [Same kind](https://www.amazon.com/dp/B07GNTG55Y) |
| Sabrent HB-UMP3 hub | 2 | $40 (est.) | $35.98 | [Same hub](https://www.amazon.com/dp/B00TPMEOYM) |
| M5 T-nuts, 100 | 1 | $12 (est.) | $6.99 | [6 mm slot](https://www.amazon.com/dp/B0BK75LJNF) |
| M5x12 screws, 100 | 1 | $9.79 | $9.49 | [Socket head](https://www.amazon.com/dp/B07NTYF2FZ) |
| M6x12 screws, 50 | 1 | $12 (est.) | $8.99 | [Socket head](https://www.amazon.com/dp/B07X1RVVC1) |
| Screw terminal plugs, 5.5 x 2.1 mm | 3 | $6 | $5.99 | [10 pack](https://www.amazon.com/dp/B07KQZZGT9) |
| CANable USB to CAN | 1 | $12 | $16.99 | [DSD TECH SH-C30A](https://www.amazon.com/dp/B0BQ5G3KLR). **Worth the extra $5**: its title says SocketCAN, which the software needs |
| ESP32 breakout boards | 3 | $18, open box | $9.99 | [3 pack](https://www.amazon.com/dp/B0DYD168RC). The page doesn't give the board width, so the guide now uses [boards sold with breakouts](https://www.amazon.com/dp/B0DPS44HCQ), $20.99 for 3 |

## Dearer on Amazon: buy elsewhere

Since 2027-01-02 the guide no longer needs the belt slides, the 139 mm hub motors, the 30120 profile, the M8x30 screws or the lift brakes: [our own base](../robot/cad/mast/README.md) replaces them.

| Part | Qty | Elsewhere | Amazon |
| --- | --- | --- | --- |
| Belt slide for the lift | 2 | $106 each before duty and freight, perhaps $250 to $350 each delivered (a guess) | [$391.53 each](https://www.amazon.com/dp/B07SSLVJQB) with shipping for 1,500 mm, 50 mm short and **without a motor**. [$732 each](https://www.amazon.com/dp/B0G48P8CZD) for a FUYU FBL60 with 1,600 mm |
| Hub motor | 2 | $30 each before duty and freight | [$91.99 each](https://www.amazon.com/dp/B07GF4VF3Q), 5 in, and a different size from the plan's 139 mm |
| Arducam B0200 camera | 2 | $56 each | [$72.99 each](https://www.amazon.com/dp/B07ZRJDTBQ) |
| DM542T stepper driver | 2 | $24 each | [$32.99 each](https://www.amazon.com/dp/B06Y5VPSFN) |
| Waveshare servo driver | 3 | $16 each | [$24.99 each](https://www.amazon.com/dp/B09SZ41RJW). For step 1's single board, shipping from Waveshare may cancel the difference |
| Victron IP22 24 V 8 A charger | 1 | $146 | Unavailable. The [IP65 model](https://www.amazon.com/dp/B07FGFRMCX) is $143.09, which isn't worth switching for |
| M8x30 screws, 50 | 1 | $18 | [$168.29](https://www.amazon.com/dp/B00BNCAJQE) |
| XT30 connectors, 10 pairs | 1 | $4.99 plus shipping | [$8.99](https://www.amazon.com/dp/B07CTRH86M). Used anyway, because HobbyKing's shipping probably costs more than the difference |

WAGO 221-415: the 10 pack showed no price; [25 cost $21.99](https://www.amazon.com/dp/B0107SYYGU). Not looked up: the capacitors and dock contacts (DigiKey), the CAN adapter's USB cable and the brackets.

## Tempting, but check first

- **Motor board:** [this one](https://www.amazon.com/dp/B0FXXQ12PC) is $58.05 delivered, against $66 at Newegg, and its title says XDrive 3.6, 56 V and *dual motor*. But the seller and brand are unknown,
  and it arrives in late January or later. Saving $8 isn't worth a board that might not take the [firmware](odrive-firmware.md). The "XDrive Mini" runs one motor, and "ODESC" is a different copy.
- **Battery:** [LGECOLFP](https://www.amazon.com/dp/B0FPFZ7XNF) is $189 delivered, $79 less than Power Queen. The [buying guide](../BUYING_GUIDE.md#cheaper-battery) lists it as an option, with its limits.
- **Servo 6 pack at $129.99:** [this one](https://www.amazon.com/dp/B0H11NCZX1) is a Hiwonder HX-30HM, not a Feetech STS3215. Don't mix it in.
- **Slides:** FUYU's page lists 15 kg (33 lb) as the FPB45's horizontal limit, and nothing for lifting straight up. Get a vertical rating from any seller before buying.

## Real prices for the guide's Amazon rows

The guide guessed these at first, and now uses the real prices. Together they come to about $389 instead of $372.

| Part | Guide | Amazon |
| --- | --- | --- |
| MGN7C carriages, 2 packs | $30 | [$22.00](https://www.amazon.com/dp/B078M5B1XZ) |
| PETG-CF filament, 3 rolls | $60 | [$56.97](https://www.amazon.com/dp/B0FS6H51LT) |
| M2 and M3 screw kit | $13 | [$9.99](https://www.amazon.com/dp/B0D6R67GHD) |
| M2 heat-set inserts, 100 | $7 | [$7.19](https://www.amazon.com/dp/B0DPQJD576), another brand in the same size |
| 3030 profile, 2 packs of 4 | $70 | [$77.98](https://www.amazon.com/dp/B0DP27149R) |
| 3060 profile, 2 x 500 mm | $40 | [$39.99](https://www.amazon.com/dp/B0FKB7XRXG) |
| 30120 profile, 800 mm | $60 | [$77.34](https://www.amazon.com/dp/B0C6FFBRXZ) |
| Flat joining plates, 10 | $20 | [$13.59](https://www.amazon.com/dp/B0FQB9CN4D); check that the holes are 30 mm apart |
| M6 T-nuts, 50 | $12 | [$6.99](https://www.amazon.com/dp/B09B3H4XM1) |
| 5 in casters, set of 4 | $60 | [$76.71](https://www.amazon.com/dp/B07D4PK7P9) |

## Optional parts, not in the guide's total

- [Rear axle](../README.md#optional-bigger-casters-and-a-pivoting-rear-axle): cheaper for the small parts, with [2 KP004 bearings at $8.99](https://www.amazon.com/dp/B0BJ68J9S7) against $16 (est.)
  and [2 SHF20 clamps at $11.89](https://www.amazon.com/dp/B07RKZN879) against $14. Dearer for the [6061 bar at $86.69](https://www.amazon.com/dp/B01M10GK4O) against $51, though that listing has sold.

## Safety plan parts

For the [safety plan](safety.md#parts), which now uses the Amazon ones marked "yes". That brings it from about $225 to about $200, including $10 for an ESP32 board.

| Part | Elsewhere | Amazon | Swap? | Why |
| --- | --- | --- | --- | --- |
| 18 lever switches | $39, [Pololu](https://www.pololu.com/product/1405) | [2 packs of 10, $13.98](https://www.amazon.com/dp/B07NZZXNP9) | **Yes** | Same size and type, 19 mm lever against 18.5 mm, 4.6 stars from 799. Neither page gives the pressing force or the hole spacing, so measure before printing mounts and test every one |
| 2 lift relays with sockets | $23 delivered | [$12.99](https://www.amazon.com/dp/B07QXXNGHR) | **Yes** | States 10 A at 28 V DC. The [$13.99 pair](https://www.amazon.com/dp/B09B1MZKYQ) I listed here before gives only an AC rating |
| 4.7 ohm, 10 W resistors | a few dollars, est. | [10 for $6.69](https://www.amazon.com/dp/B0FG25PNPX) | **Yes** | Four are needed |
| Varistors | a few dollars, est. | [12 for $9.12 delivered](https://www.amazon.com/dp/B0GWCXNKJS) | Not yet | The type has to be chosen first ([why](../sim/safety/README.md)) |
| 24 V, 40 A relay for the base | $12 | [2 for $8.99](https://www.amazon.com/dp/B089NFSP21) | **Yes** | The same pack as in the buying guide |
| Rear camera | $25, est. | [$18.99](https://www.amazon.com/dp/B0CNCSFQC1) | **Yes** | 103 degrees across, 1080p, Linux, 4.3 stars from 193. By calculation about 70 degrees up and down, and the plan needs 60 |
| Tower light with buzzer, 12 V | [$27.50](https://www.adafruit.com/products/2993) | [$22.00](https://www.amazon.com/dp/B086WTFF1D), [$29.99](https://www.amazon.com/dp/B0HQCFQ668) | No | The buzzer must work separately from the lights. Adafruit's page says it does. Here only the $29.99 one says so, and it has no reviews |
| INA228 current sensor | [$14.95](https://www.sparkfun.com/sparkfun-current-sensor-ina228-qwiic.html) | [$17.99](https://www.amazon.com/dp/B0GX5HM4X3) | No | Dearer, and doesn't mention an external shunt, which SparkFun's has connections for |
| 50 A, 75 mV shunt | about $10, est. | [$9.39](https://www.amazon.com/dp/B07MKMSXYB) | Same | One left in stock |
| 2 hardboard sheets, 2 x 4 ft | [Home Depot](https://www.homedepot.com/p/206120948), price not shown | [$60.99 for 2 in ABS](https://www.amazon.com/dp/B0H142CJG2) | No | No full-size hardboard found on Amazon. The plastic alone costs more than the whole $55 cover |
| Rubber for the flap | part of the $55 | [4 in x 10 ft, $7.99](https://www.amazon.com/dp/B0C6LKPMDL) | Fine | One roll goes round the base (about 2.8 m / 9.2 ft) |
| Foam under the arms | $10, est. | [2 sheets, 1 in thick, $11.98](https://www.amazon.com/dp/B0GW79PX35) | Not yet | It has to squash by 12 mm under a light touch, and no listing says how soft it is. Feel it in a shop |

## How the prices were looked up

These steps worked on 2027-01-01 from a Claude Code cloud session, and should work for other projects.

**Why not Amazon directly:** its `robots.txt` refuses Claude's tools by name, and ordinary web search finds listings but not prices. [SerpApi](https://serpapi.com/) sells Amazon search results
as data. Its free plan gives 250 searches a month, and this check used about 200 in all.

### Setup, once

1. Make a SerpApi account and copy the key. **Never paste it into a chat or a file.**
2. In the Claude Code cloud environment's settings, open **Network secrets** and choose **Add secret**.
3. Keep the type **Bearer**, allow the website `mcp.serpapi.com`, leave `Authorization` and `Bearer` as they are, and paste the key as the value.
4. Requests to that address now carry the key. The session never sees it. It took effect without a restart.

Use `mcp.serpapi.com`, not `serpapi.com`: SerpApi's ordinary address takes the key in the web address, which a network secret can't fill in.

### Searches

Each request below uses one search. A plain `curl` is enough:

```bash
curl -sS https://mcp.serpapi.com/mcp \
  -H 'Content-Type: application/json' -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"search","arguments":{
       "params":{"engine":"amazon","k":"AXK2035 thrust needle bearing washers","amazon_domain":"amazon.com"},"mode":"complete"}}}'
```

- **Find listings:** engine `amazon`, with the search words in `k`. The answer is JSON text inside `result.content[0].text`; `organic_results` has the `asin`, title, price, delivery, rating and number of reviews.
- **Check one listing:** engine `amazon_product`, with `asin` instead of `k`. It adds stock, seller, description, specifications and shipping cost.
- Save every answer to a file, so that looking again costs nothing. Running 4 to 8 at a time worked.

### Checking that a listing matches

1. Write down what must match *before* searching: voltage, size, model number, pack size, what's in the box.
2. Search once per part, and compare the price **per piece, with shipping**.
3. Open the product data for anything that is expensive, cheaper than expected, or easy to confuse. Look for the spec in the description, not only the title.
4. Check the brand and model there too. One "30KG 12V" servo pack turned out to be another maker's.
5. Look at stock, seller, returns, and the number of reviews as well as the stars. Several first-choice listings were unavailable.
6. Distrust odd prices: one pack of 50 screws was $168.
7. If a spec isn't stated, say so and treat the part as unconfirmed.
8. Compare with the other shop's price *with* its shipping and duty. Here those were mostly unknown, which is the main weakness of this check.

Prices are for a visitor without an account, and change often.
