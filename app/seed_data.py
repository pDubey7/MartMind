"""Realistic Indian B2B catalog fixtures: 12 suppliers, 42 products, 7 categories.

Company and GST identifiers here are illustrative fixtures for local development,
not real registrations.
"""

from __future__ import annotations

from typing import Any, TypedDict


class SupplierSeed(TypedDict):
    name: str
    city: str
    gst_no: str
    rating: float
    verified: bool


class ProductSeed(TypedDict):
    supplier: str
    title: str
    category: str
    description: str
    specs: dict[str, Any]
    price: float
    moq: int


SUPPLIERS: list[SupplierSeed] = [
    {"name": "Shakti Flow Systems Pvt Ltd", "city": "Pithampur", "gst_no": "23AABCS1429P1ZQ",
     "rating": 4.5, "verified": True},
    {"name": "Rajkot Pump Works", "city": "Rajkot", "gst_no": "24AACFR8821K1Z5",
     "rating": 4.1, "verified": True},
    {"name": "SafeGuard Industrial Supplies", "city": "Ludhiana", "gst_no": "03AAGCS7712M1ZH",
     "rating": 4.3, "verified": True},
    {"name": "Karma Safety Solutions", "city": "Pune", "gst_no": "27AAECK5590L1ZB",
     "rating": 3.9, "verified": False},
    {"name": "Gujarat Packaging Industries", "city": "Ahmedabad", "gst_no": "24AABCG3341N1ZR",
     "rating": 4.4, "verified": True},
    {"name": "Nova Pack Solutions", "city": "Vasai", "gst_no": "27AAHCN9082J1ZT",
     "rating": 3.7, "verified": False},
    {"name": "Tirupur Knit Exports", "city": "Tirupur", "gst_no": "33AAFCT2210H1ZV",
     "rating": 4.6, "verified": True},
    {"name": "Bhilwara Suiting Mills", "city": "Bhilwara", "gst_no": "08AACCB6673F1ZW",
     "rating": 4.0, "verified": True},
    {"name": "Lumina LED Technologies", "city": "Noida", "gst_no": "09AAGCL4408D1ZP",
     "rating": 4.2, "verified": True},
    {"name": "Surya Lighting Co", "city": "Coimbatore", "gst_no": "33AABFS1177G1ZM",
     "rating": 3.8, "verified": False},
    {"name": "Precision Gears & Components", "city": "Coimbatore", "gst_no": "33AACCP9931B1ZK",
     "rating": 4.7, "verified": True},
    {"name": "Faridabad Auto Components", "city": "Faridabad", "gst_no": "06AADCF5520E1ZN",
     "rating": 4.0, "verified": True},
]

PRODUCTS: list[ProductSeed] = [
    # ---------------- Industrial Pumps ----------------
    {"supplier": "Shakti Flow Systems Pvt Ltd",
     "title": "Stainless Steel Centrifugal Monoblock Pump 5 HP",
     "category": "Industrial Pumps",
     "description": "Heavy-duty SS-304 centrifugal monoblock pump for irrigation and process "
                    "water transfer. Dynamically balanced impeller keeps vibration low during "
                    "continuous duty, and the mechanical seal handles mildly abrasive water.",
     "specs": {"power": "5 HP", "material": "SS-304", "max_head": "42 m",
               "discharge": "600 LPM", "outlet_size": "2 inch", "phase": "Three Phase",
               "warranty": "12 months"},
     "price": 24500, "moq": 2},
    {"supplier": "Shakti Flow Systems Pvt Ltd",
     "title": "Openwell Submersible Pump 3 HP Single Phase",
     "category": "Industrial Pumps",
     "description": "Openwell submersible pump designed for farm wells and overhead tank "
                    "filling. Thermal overload protection cuts out on dry run, and the "
                    "corrosion-resistant body suits hard-water regions.",
     "specs": {"power": "3 HP", "material": "Cast Iron", "max_head": "28 m",
               "discharge": "450 LPM", "phase": "Single Phase", "insulation": "Class F"},
     "price": 16800, "moq": 2},
    {"supplier": "Shakti Flow Systems Pvt Ltd",
     "title": "Chemical Process Pump PP Lined 7.5 HP",
     "category": "Industrial Pumps",
     "description": "Polypropylene-lined process pump for acid and alkali transfer in "
                    "pharmaceutical and electroplating plants. Sealless magnetic drive removes "
                    "the usual leak path at the shaft.",
     "specs": {"power": "7.5 HP", "material": "PP Lined", "drive": "Magnetic Sealless",
               "max_temp": "80 C", "ph_range": "1-14", "discharge": "300 LPM"},
     "price": 68000, "moq": 1},
    {"supplier": "Rajkot Pump Works",
     "title": "Diesel Engine Driven Dewatering Pump 10 HP",
     "category": "Industrial Pumps",
     "description": "Skid-mounted diesel dewatering pump for construction sites and mines "
                    "without reliable grid power. Self-priming to 7 metres and handles solids "
                    "up to 20 mm without clogging.",
     "specs": {"power": "10 HP", "fuel": "Diesel", "suction_lift": "7 m",
               "solids_handling": "20 mm", "discharge": "1200 LPM", "tank_capacity": "12 L"},
     "price": 89000, "moq": 1},
    {"supplier": "Rajkot Pump Works",
     "title": "Rotary Gear Pump for Oil Transfer 2 HP",
     "category": "Industrial Pumps",
     "description": "Cast-iron rotary gear pump for lubricating oil, furnace oil and molasses "
                    "transfer. Positive displacement design holds flow steady even as viscosity "
                    "changes with temperature.",
     "specs": {"power": "2 HP", "material": "Cast Iron", "viscosity_range": "up to 1000 cSt",
               "discharge": "120 LPM", "max_pressure": "10 bar"},
     "price": 21500, "moq": 2},
    {"supplier": "Rajkot Pump Works",
     "title": "Vertical Multistage Booster Pump 5 HP",
     "category": "Industrial Pumps",
     "description": "Vertical multistage pump for high-rise water boosting and RO plant feed. "
                    "Compact footprint and quiet operation make it suitable for basement pump "
                    "rooms in commercial buildings.",
     "specs": {"power": "5 HP", "material": "SS-316", "stages": 8, "max_head": "95 m",
               "discharge": "220 LPM", "noise": "below 62 dB"},
     "price": 54000, "moq": 1},

    # ---------------- Safety Gear ----------------
    {"supplier": "SafeGuard Industrial Supplies",
     "title": "Industrial Safety Helmet with Ratchet Suspension",
     "category": "Safety Gear",
     "description": "HDPE safety helmet conforming to IS 2925 with a six-point ratchet "
                    "suspension for all-day comfort. UV-stabilised shell resists cracking in "
                    "outdoor site use.",
     "specs": {"material": "HDPE", "standard": "IS 2925", "suspension": "6-point Ratchet",
               "colors": ["White", "Yellow", "Blue", "Red"], "weight": "340 g"},
     "price": 285, "moq": 100},
    {"supplier": "SafeGuard Industrial Supplies",
     "title": "Cut Resistant Kevlar Gloves Level 5",
     "category": "Safety Gear",
     "description": "Level 5 cut-resistant gloves with a Kevlar liner and PU-coated palm for "
                    "grip on oily components. Suited to sheet metal handling and glass work.",
     "specs": {"cut_level": "Level 5 (EN 388)", "liner": "Kevlar", "coating": "Polyurethane",
               "sizes": ["M", "L", "XL"], "length": "24 cm"},
     "price": 195, "moq": 200},
    {"supplier": "SafeGuard Industrial Supplies",
     "title": "Full Body Safety Harness Double Lanyard",
     "category": "Safety Gear",
     "description": "Full-body fall-arrest harness with double lanyard and shock absorber for "
                    "work at height. Adjustable thigh and chest straps fit over winter workwear.",
     "specs": {"standard": "EN 361", "webbing": "Polyester 45 mm", "d_rings": 3,
               "capacity": "140 kg", "lanyard": "Double with Shock Absorber"},
     "price": 2450, "moq": 20},
    {"supplier": "SafeGuard Industrial Supplies",
     "title": "Chemical Splash Safety Goggles Anti-Fog",
     "category": "Safety Gear",
     "description": "Indirect-vent goggles with an anti-fog polycarbonate lens for laboratory "
                    "and chemical handling. Fits over most prescription spectacles.",
     "specs": {"lens": "Polycarbonate Anti-Fog", "standard": "IS 8940", "ventilation": "Indirect",
               "uv_protection": "99.9%", "otg_compatible": True},
     "price": 165, "moq": 100},
    {"supplier": "Karma Safety Solutions",
     "title": "Steel Toe Safety Shoes ISI Marked",
     "category": "Safety Gear",
     "description": "Leather safety shoes with a 200J steel toe cap and puncture-resistant "
                    "midsole. Oil and slip resistant PU sole for workshop floors.",
     "specs": {"toe_cap": "Steel 200J", "sole": "Dual Density PU", "upper": "Buffalo Leather",
               "standard": "IS 15298", "sizes": ["6", "7", "8", "9", "10", "11"]},
     "price": 1250, "moq": 50},
    {"supplier": "Karma Safety Solutions",
     "title": "Reflective Safety Jacket Class 2",
     "category": "Safety Gear",
     "description": "High-visibility polyester jacket with 50 mm reflective tape for road and "
                    "night-shift work. Breathable mesh keeps it wearable through Indian summers.",
     "specs": {"fabric": "Polyester Mesh", "tape_width": "50 mm", "class": "Class 2",
               "closure": "Velcro", "colors": ["Fluorescent Green", "Orange"]},
     "price": 175, "moq": 200},
    {"supplier": "Karma Safety Solutions",
     "title": "Disposable N95 Respirator Mask FFP2",
     "category": "Safety Gear",
     "description": "Five-layer N95 respirator with an adjustable nose clip and head straps for "
                    "dust-heavy environments such as grinding and cement handling.",
     "specs": {"filtration": "95% at 0.3 micron", "layers": 5, "standard": "IS 9473 FFP2",
               "strap": "Head Loop", "exhalation_valve": False},
     "price": 22, "moq": 1000},
    {"supplier": "Karma Safety Solutions",
     "title": "Welding Face Shield with Auto Darkening Filter",
     "category": "Safety Gear",
     "description": "Auto-darkening welding helmet switching from shade 4 to 9-13 in 0.1 ms. "
                    "Solar assisted with replaceable battery for shop-floor MIG and TIG work.",
     "specs": {"shade_range": "DIN 9-13", "switching_time": "0.1 ms", "power": "Solar + Battery",
               "viewing_area": "98 x 43 mm", "grinding_mode": True},
     "price": 2850, "moq": 10},

    # ---------------- Packaging ----------------
    {"supplier": "Gujarat Packaging Industries",
     "title": "Corrugated Shipping Box 5 Ply 18x12x10 inch",
     "category": "Packaging",
     "description": "Five-ply corrugated box with 180 GSM kraft liner for e-commerce and export "
                    "shipping. Bursting strength tested to survive multi-hop transit.",
     "specs": {"ply": "5 Ply", "size": "18 x 12 x 10 inch", "bursting_strength": "16 kg/cm2",
               "gsm": "180 GSM Kraft", "print": "Plain Brown"},
     "price": 62, "moq": 500},
    {"supplier": "Gujarat Packaging Industries",
     "title": "BOPP Self Adhesive Packing Tape 48mm",
     "category": "Packaging",
     "description": "BOPP packing tape with hot-melt adhesive that holds on dusty corrugated "
                    "surfaces. Supplied in 65-metre rolls, transparent or brown.",
     "specs": {"width": "48 mm", "length": "65 m", "thickness": "40 micron",
               "adhesive": "Hot Melt", "colors": ["Transparent", "Brown"]},
     "price": 34, "moq": 720},
    {"supplier": "Gujarat Packaging Industries",
     "title": "Stretch Wrap Film Roll 23 Micron",
     "category": "Packaging",
     "description": "LLDPE stretch wrap for pallet stabilisation in warehouses, with roughly "
                    "250% stretch before failure. Cast film for quiet, low-effort manual wrapping.",
     "specs": {"material": "LLDPE Cast", "thickness": "23 micron", "width": "500 mm",
               "roll_weight": "2.5 kg", "stretch": "250%"},
     "price": 245, "moq": 60},
    {"supplier": "Gujarat Packaging Industries",
     "title": "HDPE Woven Sack 50 kg Laminated",
     "category": "Packaging",
     "description": "Laminated HDPE woven sacks for cement, fertiliser and grain packing. "
                    "UV-treated fabric holds up through outdoor stacking.",
     "specs": {"capacity": "50 kg", "fabric": "HDPE Woven Laminated", "gsm": "90 GSM",
               "size": "60 x 100 cm", "uv_treated": True, "printing": "Up to 3 colours"},
     "price": 18, "moq": 2000},
    {"supplier": "Nova Pack Solutions",
     "title": "Air Bubble Wrap Roll 1 metre x 100 metre",
     "category": "Packaging",
     "description": "Cushioning bubble wrap for fragile goods, glassware and electronics. "
                    "10 mm bubbles retain air through repeated handling.",
     "specs": {"bubble_size": "10 mm", "width": "1 m", "length": "100 m",
               "material": "LDPE", "gsm": "45 GSM"},
     "price": 780, "moq": 20},
    {"supplier": "Nova Pack Solutions",
     "title": "Vacuum Pouch Nylon PE 8x12 inch",
     "category": "Packaging",
     "description": "Nylon-PE co-extruded vacuum pouches for meat, cheese and dry fruit "
                    "packing. High barrier structure extends shelf life under refrigeration.",
     "specs": {"size": "8 x 12 inch", "structure": "Nylon + PE", "thickness": "70 micron",
               "food_grade": True, "boil_safe": "up to 95 C"},
     "price": 4.5, "moq": 5000},
    {"supplier": "Nova Pack Solutions",
     "title": "PET Jar 500 ml Food Grade with Cap",
     "category": "Packaging",
     "description": "Transparent food-grade PET jars for spices, pickles and dry snacks, "
                    "supplied with tamper-evident caps and wad seals.",
     "specs": {"capacity": "500 ml", "material": "Food Grade PET", "neck_size": "83 mm",
               "cap": "Tamper Evident with Wad", "weight": "38 g"},
     "price": 12, "moq": 1000},

    # ---------------- Textiles ----------------
    {"supplier": "Tirupur Knit Exports",
     "title": "Cotton Single Jersey Knitted Fabric 180 GSM",
     "category": "Textiles",
     "description": "Combed cotton single jersey for t-shirts and innerwear, reactive dyed "
                    "with good wash fastness. Available in open width or tubular.",
     "specs": {"composition": "100% Combed Cotton", "gsm": "180 GSM", "knit": "Single Jersey",
               "width": "70 inch", "dyeing": "Reactive", "shrinkage": "below 5%"},
     "price": 340, "moq": 500},
    {"supplier": "Tirupur Knit Exports",
     "title": "Polyester Cotton Blend Pique Fabric 220 GSM",
     "category": "Textiles",
     "description": "65/35 poly-cotton pique for corporate polo shirts and uniforms. The blend "
                    "keeps creasing down through long shifts.",
     "specs": {"composition": "65% Polyester 35% Cotton", "gsm": "220 GSM", "knit": "Pique",
               "width": "68 inch", "finish": "Bio-washed"},
     "price": 295, "moq": 500},
    {"supplier": "Tirupur Knit Exports",
     "title": "Terry Cotton Bath Towel 500 GSM",
     "category": "Textiles",
     "description": "Ring-spun cotton bath towels with double-stitched hems, made for hotel and "
                    "hospital laundry cycles. Bulk packed in bales of 50.",
     "specs": {"gsm": "500 GSM", "size": "75 x 150 cm", "composition": "100% Cotton",
               "weave": "Terry", "packing": "Bale of 50"},
     "price": 385, "moq": 100},
    {"supplier": "Tirupur Knit Exports",
     "title": "Fleece Fabric Anti Pill 280 GSM",
     "category": "Textiles",
     "description": "Anti-pill polar fleece for winter wear and blankets, brushed on both "
                    "sides. Holds its surface after repeated washing.",
     "specs": {"composition": "100% Polyester", "gsm": "280 GSM", "finish": "Anti Pill",
               "width": "60 inch", "brushing": "Double Sided"},
     "price": 210, "moq": 300},
    {"supplier": "Bhilwara Suiting Mills",
     "title": "Poly Viscose Suiting Fabric 240 GSM",
     "category": "Textiles",
     "description": "Poly-viscose suiting with a soft drape and wrinkle-resistant finish for "
                    "formal trousers and blazers. Piece-dyed in solids and subtle checks.",
     "specs": {"composition": "70% Polyester 30% Viscose", "gsm": "240 GSM", "width": "58 inch",
               "finish": "Wrinkle Resistant", "patterns": ["Solid", "Check", "Stripe"]},
     "price": 265, "moq": 300},
    {"supplier": "Bhilwara Suiting Mills",
     "title": "Cotton Denim Fabric 12 Oz Indigo",
     "category": "Textiles",
     "description": "Ring-spun indigo denim in 3/1 right-hand twill for jeans and workwear. "
                    "Rope-dyed for the fade behaviour buyers expect.",
     "specs": {"composition": "100% Cotton", "weight": "12 Oz", "weave": "3/1 RHT",
               "width": "58 inch", "dyeing": "Rope Dyed Indigo", "sanforized": True},
     "price": 320, "moq": 500},
    {"supplier": "Bhilwara Suiting Mills",
     "title": "Flame Retardant Workwear Fabric 260 GSM",
     "category": "Textiles",
     "description": "Inherently flame-retardant cotton-blend fabric for welding and refinery "
                    "coveralls. Retains its FR property across 50 industrial washes.",
     "specs": {"composition": "88% Cotton 12% Nylon", "gsm": "260 GSM", "standard": "EN 11612",
               "width": "60 inch", "wash_durability": "50 washes"},
     "price": 690, "moq": 200},

    # ---------------- LED Lighting ----------------
    {"supplier": "Lumina LED Technologies",
     "title": "LED High Bay Light 150W IP65",
     "category": "LED Lighting",
     "description": "150 W UFO high bay for warehouses and factory sheds, with a die-cast "
                    "aluminium heat sink and 130 lm/W efficacy. Suits 8-12 metre mounting.",
     "specs": {"wattage": "150 W", "lumens": "19500 lm", "efficacy": "130 lm/W",
               "ip_rating": "IP65", "cct": "6500K", "beam_angle": "120 degree",
               "warranty": "24 months"},
     "price": 4250, "moq": 10},
    {"supplier": "Lumina LED Technologies",
     "title": "LED Street Light 90W with Surge Protection",
     "category": "LED Lighting",
     "description": "IP66 street light with 10 kV surge protection for municipal and campus "
                    "roads. Toughened glass optic keeps the beam on the carriageway.",
     "specs": {"wattage": "90 W", "lumens": "11700 lm", "ip_rating": "IP66",
               "surge_protection": "10 kV", "cct": "5700K", "driver": "Constant Current",
               "lifespan": "50000 hours"},
     "price": 3600, "moq": 20},
    {"supplier": "Lumina LED Technologies",
     "title": "LED Panel Light 36W Recessed 2x2",
     "category": "LED Lighting",
     "description": "Edge-lit 2x2 recessed panel for offices and retail ceilings, with a "
                    "uniform diffuser and flicker-free driver.",
     "specs": {"wattage": "36 W", "lumens": "3600 lm", "size": "595 x 595 mm",
               "cct": "4000K", "cri": "Ra > 80", "mounting": "Recessed"},
     "price": 1150, "moq": 25},
    {"supplier": "Lumina LED Technologies",
     "title": "LED Flood Light 200W Slim SMD",
     "category": "LED Lighting",
     "description": "Slim SMD flood light for facades, ports and stadium perimeters. "
                    "Aluminium housing with tempered glass front for outdoor duty.",
     "specs": {"wattage": "200 W", "lumens": "24000 lm", "ip_rating": "IP66",
               "cct": "6500K", "body": "Die Cast Aluminium", "voltage": "AC 100-277V"},
     "price": 5400, "moq": 10},
    {"supplier": "Surya Lighting Co",
     "title": "Solar LED Street Light 40W All in One",
     "category": "LED Lighting",
     "description": "Integrated solar street light with a LiFePO4 battery and motion sensor, "
                    "for sites without a grid connection. Three rainy days of autonomy.",
     "specs": {"wattage": "40 W", "battery": "LiFePO4 30Ah", "panel": "60 W Monocrystalline",
               "autonomy": "3 rainy days", "sensor": "PIR Motion", "ip_rating": "IP65"},
     "price": 8900, "moq": 5},
    {"supplier": "Surya Lighting Co",
     "title": "LED Tube Light 20W T8 4 Feet",
     "category": "LED Lighting",
     "description": "Four-foot T8 retrofit tube for offices, schools and hospitals. Direct "
                    "replacement for 36 W fluorescent tubes with no ballast rewiring.",
     "specs": {"wattage": "20 W", "lumens": "2000 lm", "length": "4 feet", "base": "G13",
               "cct": "6500K", "body": "Aluminium + PC"},
     "price": 185, "moq": 100},
    {"supplier": "Surya Lighting Co",
     "title": "LED Bulkhead Light 18W Weatherproof",
     "category": "LED Lighting",
     "description": "Weatherproof bulkhead for staircases, corridors and jetties. "
                    "Polycarbonate body resists salt spray in coastal installations.",
     "specs": {"wattage": "18 W", "lumens": "1800 lm", "ip_rating": "IP65",
               "body": "Polycarbonate", "cct": "4000K", "mounting": "Surface"},
     "price": 640, "moq": 50},

    # ---------------- Machine Parts ----------------
    {"supplier": "Precision Gears & Components",
     "title": "Helical Gearbox 1.5 HP Ratio 30:1",
     "category": "Machine Parts",
     "description": "Foot-mounted helical gearbox with case-hardened alloy steel gears for "
                    "conveyors and mixers. Ground tooth profile keeps running noise low.",
     "specs": {"power": "1.5 HP", "ratio": "30:1", "output_rpm": "47 RPM",
               "mounting": "Foot Mounted", "material": "Case Hardened Alloy Steel",
               "lubrication": "Oil Bath"},
     "price": 12500, "moq": 2},
    {"supplier": "Precision Gears & Components",
     "title": "Deep Groove Ball Bearing 6205 ZZ",
     "category": "Machine Parts",
     "description": "Chrome steel 6205 ZZ bearing with metal shields, for electric motors, "
                    "pumps and gearboxes. Grade C3 clearance for high-speed use.",
     "specs": {"bore": "25 mm", "outer_diameter": "52 mm", "width": "15 mm",
               "material": "Chrome Steel GCr15", "seal": "Metal Shield ZZ",
               "clearance": "C3", "max_rpm": "14000"},
     "price": 145, "moq": 100},
    {"supplier": "Precision Gears & Components",
     "title": "Timing Belt Pulley HTD 5M 30 Teeth",
     "category": "Machine Parts",
     "description": "Aluminium HTD 5M timing pulley for CNC and packaging machinery, supplied "
                    "with a pilot bore for finish machining to your shaft.",
     "specs": {"profile": "HTD 5M", "teeth": 30, "material": "Aluminium 6061",
               "belt_width": "15 mm", "bore": "Pilot Bore 8 mm", "flanges": "Both Sides"},
     "price": 480, "moq": 20},
    {"supplier": "Precision Gears & Components",
     "title": "Linear Motion Guide Rail HGR20 1000mm",
     "category": "Machine Parts",
     "description": "Hardened and ground HGR20 linear rail for CNC routers and 3D printers. "
                    "Supplied with two flange blocks per rail.",
     "specs": {"size": "HGR20", "length": "1000 mm", "material": "Bearing Steel GCr15",
               "hardness": "58-62 HRC", "accuracy": "H Class", "blocks_included": 2},
     "price": 3200, "moq": 4},
    {"supplier": "Faridabad Auto Components",
     "title": "Hydraulic Cylinder Double Acting 100mm Bore",
     "category": "Machine Parts",
     "description": "Double-acting hydraulic cylinder with a hard-chrome plated rod for presses "
                    "and tipper applications. Nitrile seals rated to 210 bar.",
     "specs": {"bore": "100 mm", "rod_diameter": "56 mm", "stroke": "500 mm",
               "max_pressure": "210 bar", "rod_finish": "Hard Chrome Plated",
               "seals": "Nitrile"},
     "price": 18500, "moq": 1},
    {"supplier": "Faridabad Auto Components",
     "title": "Pneumatic Solenoid Valve 5/2 Way 1/4 inch",
     "category": "Machine Parts",
     "description": "5/2-way single-solenoid valve for pneumatic cylinder control on automation "
                    "lines. Manual override assists commissioning and fault-finding.",
     "specs": {"type": "5/2 Way Single Solenoid", "port_size": "1/4 inch BSP",
               "voltage": "24V DC", "pressure_range": "1.5-8 bar", "response_time": "20 ms",
               "manual_override": True},
     "price": 890, "moq": 10},
    {"supplier": "Faridabad Auto Components",
     "title": "Industrial Chain Sprocket 08B 25 Teeth",
     "category": "Machine Parts",
     "description": "Hardened 08B simplex sprocket for roller chain drives on conveyors and "
                    "agricultural machinery. Teeth induction hardened for wear life.",
     "specs": {"chain_type": "08B Simplex", "teeth": 25, "pitch": "12.7 mm",
               "material": "C45 Steel", "hardening": "Induction Hardened Teeth",
               "bore": "Pilot Bore"},
     "price": 420, "moq": 25},

    # ---------------- Material Handling (7th category) ----------------
    {"supplier": "Faridabad Auto Components",
     "title": "Hydraulic Pallet Truck 2.5 Ton",
     "category": "Material Handling",
     "description": "Hand pallet truck with a 2.5 tonne capacity and nylon steer wheels for "
                    "warehouse floors. Three-position control lever for lift, lower and neutral.",
     "specs": {"capacity": "2500 kg", "fork_length": "1150 mm", "fork_width": "550 mm",
               "min_height": "85 mm", "max_height": "200 mm", "wheels": "Nylon"},
     "price": 16500, "moq": 2},
    {"supplier": "SafeGuard Industrial Supplies",
     "title": "Chain Pulley Block 2 Ton 3 Metre Lift",
     "category": "Material Handling",
     "description": "Manual chain pulley block with an alloy steel load chain and a safety "
                    "latch hook, for workshop lifting and machinery installation.",
     "specs": {"capacity": "2000 kg", "lift_height": "3 m", "chain": "Alloy Steel Grade 80",
               "hook": "Safety Latch", "test_load": "150% of rated", "weight": "18 kg"},
     "price": 7800, "moq": 2},
    {"supplier": "Gujarat Packaging Industries",
     "title": "Plastic Pallet 1200x1000 mm Heavy Duty",
     "category": "Material Handling",
     "description": "HDPE four-way entry pallet for cold storage and export shipments. "
                    "Does not absorb moisture, and needs no fumigation certificate.",
     "specs": {"size": "1200 x 1000 mm", "material": "Virgin HDPE", "entry": "4 Way",
               "static_load": "4000 kg", "dynamic_load": "1200 kg", "weight": "14 kg"},
     "price": 2350, "moq": 20},
]
