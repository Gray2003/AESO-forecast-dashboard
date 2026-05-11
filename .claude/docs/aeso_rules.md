================================================================================
  AESO MARKET RULE BOOK
  Alberta Electric System Operator — Wholesale Power Market
  Jurisdiction: Province of Alberta, Canada
  Last Reviewed: 2026-04
================================================================================

--------------------------------------------------------------------------------
SECTION 0: ABBREVIATIONS & DEFINITIONS
--------------------------------------------------------------------------------

AESO    Alberta Electric System Operator — market and system operator
AIES    Alberta Interconnected Electric System — the physical grid
AUC     Alberta Utilities Commission — economic regulator (rates, tariffs)
MSA     Market Surveillance Administrator — independent market monitor
AML     Attempt to Manipulate the Longrun market — prohibited conduct
EPSC    Energy Price Setting Cap — hard price ceiling ($999.99/MWh)
SMP     System Marginal Price — real-time pool price (10-min interval average)
POOL    Alberta's real-time energy-only spot market (no DA market)
IES     Interchange Energy Scheduling — inter-provincial import/export
ETS     Energy Trading System — AESO's online portal for offers/registration
CSD     Current Supply Demand — real-time system data published by AESO
NGX     Natural Gas Exchange (now ICE NGX) — the primary forward trading venue
ICE     Intercontinental Exchange — parent of NGX
AECO    AECO C Hub — Alberta's primary natural gas benchmark price hub
PP      Pool Participant — any registered entity that buys/sells in the pool
DTS     Dispatch Transactions System
MOO     Must-Offer Obligation — requirement for registered generators to offer
SC      Supply Cushion — available generation minus current demand (MW)
OR      Operating Reserve — capacity held back for contingency (MW)
SR      Spinning Reserve — online generation ready to ramp within 10 minutes
NSD     Non-Spinning Dispatch — offline generation dispatchable within 10 min
TFO     Transmission Facility Owner — owns and maintains transmission assets
DFO     Distribution Facility Owner — owns and maintains distribution assets
WECC    Western Electricity Coordinating Council — reliability standards body
NERC    North American Electric Reliability Corporation — continental standards
RAR     Reliability Adequacy Requirement — annual installed capacity standard
ISO     Independent System Operator (AESO is Alberta's ISO)
WEM     Wholesale Electricity Market — Alberta's deregulated market
ENMAX   City of Calgary-owned utility (major load/retail entity)
EPCOR   City of Edmonton-owned utility (major load/retail entity)
DA      Day-Ahead — used loosely; AESO has NO formal DA market
RT      Real-Time — AESO is a real-time-only energy market
FERC    Federal Energy Regulatory Commission — US regulator (NOT applicable to AESO)
HE      Hour Ending — convention for labeling hours (HE01 = midnight to 1AM)
MPT     Mountain Prevailing Time — AESO's local time zone
TIE     Tie-Line — interconnection with BC, Saskatchewan, Montana

--------------------------------------------------------------------------------
SECTION 1: MARKET OVERVIEW
--------------------------------------------------------------------------------

Structure:
  - Energy-only, real-time pool market (no formal day-ahead market)
  - Single province-wide clearing price (no nodal/LMP pricing)
  - Deregulated since 1996; fully competitive since 2001
  - Merit-order dispatch: lowest-cost offers dispatched first

Price Formation:
  - Dispatch interval: 10 minutes (6 per hour)
  - Pool price = simple average of the 6 interval prices within each clock hour
  - Published hourly on AESO website (30-minute delay in real-time)
  - Price cap (EPSC): $999.99/MWh (hard ceiling — offers above are capped)
  - Price floor: $0/MWh (generators may offer at $0 but not below)
  - Negative prices are NOT a standard feature of AESO pool (unlike PJM/ERCOT)
    Exception: negative pool prices can technically result from import schedules
    but are extremely rare and short-lived

Forecast Horizons Relevant to AESO:
  - 5-min:   RT SMP signal — no directly liquid 5-min trading product;
             used for dispatch optimization and monitoring
  - Hourly:  Hourly pool price shape — informs composition of daily NGX contracts
  - 2-3 hr:  Generator offer submission window — most operationally critical
             Generators must finalize offers ~2 hours before operating hour
  - Daily:   Next-day flat/peak/off-peak — maps directly to ICE NGX daily contracts
             PRIMARY TRADEABLE HORIZON — highest liquidity

--------------------------------------------------------------------------------
SECTION 2: STAKEHOLDERS & ROLES
--------------------------------------------------------------------------------

AESO (Market & System Operator):
  - Operates the real-time pool
  - Dispatches generation on a 10-minute merit-order basis
  - Publishes CSD data, price forecasts, capability forecasts
  - Administers pool participant registration
  - Sets and enforces market rules (with AUC approval)
  - Conducts long-run adequacy planning (RAR)

AUC (Economic Regulator):
  - Approves AESO tariffs and rules
  - Adjudicates disputes between market participants
  - Approves new transmission and generation projects
  - Does NOT set the pool price (market sets it)

MSA (Market Surveillance Administrator):
  - Independent body monitoring for market manipulation and rule violations
  - Investigates complaints and anomalous price events
  - Publishes quarterly market reports
  - Can recommend rule changes to AUC

TFOs (Transmission Facility Owners):
  - AltaLink, ATCO Electric, ENMAX Transmission, EPCOR Transmission
  - Own and maintain high-voltage transmission infrastructure
  - Paid regulated returns (not market participants for energy)
  - Must provide open access to generation and load

Pool Participants (PPs) — categories:
  a) Generation PP: owns or operates generation assets (MW dispatch offers)
  b) Load PP: large industrial consumers buying directly from the pool
  c) Retailer: buys from pool, sells to end-use customers at retail rates
  d) Trader/Broker: financial participant; trades NGX forwards, no physical assets
  e) Importer/Exporter: schedules power across tie-lines (BC, SK, MT)

Metering Agent:
  - Responsible for meter reading and data submission to AESO
  - Must be a registered CSD metering agent
  - Metering data used for settlement

--------------------------------------------------------------------------------
SECTION 3: GENERATION — OFFER SUBMISSION RULES
--------------------------------------------------------------------------------

Must-Offer Obligation (MOO):
  - All registered generation assets MUST submit energy offers every hour
  - Failure to offer results in regulatory penalties
  - Exemptions: planned outages with prior AESO notification, force majeure

Offer Structure (Energy Offers):
  - Up to 7 price/quantity pairs (tranches) per asset per hour
  - Each tranche: [MW block] at [$/MWh price]
  - Offers are monotonically increasing (each tranche price ≥ previous tranche)
  - Maximum offer price: $999.99/MWh (EPSC)
  - Minimum offer price: $0/MWh

Offer Submission Deadline:
  - PRIMARY RULE: Offers for hour HE-X must be submitted no later than
    2 hours before the start of hour HE-X
    Example: Offer for HE-14 (1PM–2PM MPT) must be in by 11:00 AM MPT
  - Offers can be updated up to the deadline (last submission wins)
  - After the deadline: offers are locked; AESO dispatches from submitted stack
  - Emergency changes: AESO can request emergency offer revisions during
    system emergencies (very rare)

Offer Submission Channel:
  - ETS (Energy Trading System) — AESO's secure web portal
  - API submission available for registered participants
  - Manual phone submission available as backup (requires pre-authorization)

Operating Reserve Offers:
  - Spinning Reserve (SR): online capacity available within 10 minutes
  - Non-Spinning/Supplemental Reserve (NSD): offline, available within 10 min
  - Offered separately from energy offers
  - AESO procures OR daily via a separate market clearing process
  - OR prices are set by the marginal reserve offer (not energy price)

Capacity Withholding:
  - Prohibited: deliberately withholding available capacity to inflate price
  - MSA monitors offer patterns for evidence of physical/economic withholding
  - Penalty: regulatory action, potential suspension of registration

--------------------------------------------------------------------------------
SECTION 4: LOAD & IMPORT/EXPORT RULES
--------------------------------------------------------------------------------

Large Industrial Load (Direct Connect):
  - Industrial consumers >1 MW may register as Load PPs
  - May participate in Demand Response (DR) programs
  - Submit load schedules to AESO (not price-setting)

Importers/Exporters:
  - Must hold a valid IES (Interchange Energy Scheduling) agreement
  - Tie-lines: BC (Path 1 & 3), Saskatchewan, Montana
  - Schedule submissions: up to 2 hours before operating hour (same as generation)
  - Import/export volumes affect pool price (imports increase supply, reduce price)
  - WECC reliability rules apply to all tie-line transactions

Retailers:
  - Purchase from pool at spot price + AESO tariff
  - Sell to end-use customers (residential/commercial) at regulated or market rates
  - Must maintain credit support with AESO (Letter of Credit or cash deposit)

--------------------------------------------------------------------------------
SECTION 5: FORWARD MARKET (ICE NGX)
--------------------------------------------------------------------------------

Products:
  - Flat Power (24x7): settles at arithmetic mean of ALL 24 hourly pool prices
  - Peak Power: settles at mean of HE08–HE23 Mon–Sat (Peak hours)
  - Off-Peak Power: settles at mean of off-peak hours (complement of peak)
  - Super Peak: settles at mean of HE17–HE22 Mon–Sat
  - Monthly forwards: trade up to 12 months ahead
  - Daily (prompt): trade day-before, close ~4:00 PM MPT

Settlement:
  - Cash-settled against published AESO pool prices
  - No physical delivery obligation
  - Settlement currency: CAD
  - Counterparty: ICE NGX acts as central counterparty (cleared)

Liquidity Note:
  - Daily flat contract is most liquid (AESO primary benchmark)
  - Peak/off-peak spreads have lower liquidity
  - Minimum viable position: avoid exceeding ~5% of average daily volume
    Do NOT use 20%+ of daily volume as position sizing benchmark
  - Monthly forwards more liquid than individual daily contracts for longer horizons

Credit & Margining:
  - ICE NGX requires initial margin + variation margin
  - Margin calls on losing positions are daily (mark-to-market)
  - Letter of Credit or cash accepted as collateral

--------------------------------------------------------------------------------
SECTION 6: SETTLEMENT & PAYMENT
--------------------------------------------------------------------------------

Pool Settlement:
  - AESO calculates net pool position for each PP each hour
  - Settlement = (actual generation or load) × (pool price) ± adjustments
  - Preliminary settlement: T+3 business days
  - Final settlement: T+45 business days (after meter data finalized)
  - Disputes: must be filed with AESO within 90 days of preliminary settlement

Payment:
  - Net sellers (generators) receive payment from AESO
  - Net buyers (load, importers) pay AESO
  - Payment cycle: monthly netting
  - Credit support required: all PPs must maintain credit with AESO

Uplift Charges:
  - System costs not recovered through pool price (e.g., OR procurement, must-run)
  - Allocated to load PPs proportionally
  - Published monthly

--------------------------------------------------------------------------------
SECTION 7: COMPLIANCE & MONITORING
--------------------------------------------------------------------------------

Market Manipulation (prohibited conduct):
  - Physical withholding: refusing to dispatch available capacity
  - Economic withholding: offering capacity at prices designed to set a high price
    while knowing it will not be dispatched (AML violations)
  - False offer submission: submitting incorrect capability data
  - Wash trading on NGX

MSA Monitoring Tools:
  - Real-time offer stack analysis vs. CSD availability
  - Post-hoc price spike analysis (who set the price, why)
  - Offer pattern analysis over rolling 30/90-day windows
  - Cross-market surveillance (pool + NGX)

Penalties:
  - AUC can impose administrative penalties up to $1,000,000/day
  - Suspension or revocation of PP registration
  - Referral to RCMP for criminal market manipulation (rare)

Reporting Obligations:
  - Material outage notification: within 30 minutes of unplanned outage
  - Planned outage: submit to AESO via ETS minimum 2 business days in advance
  - Long-term outage planning: annual generation capability submissions

--------------------------------------------------------------------------------
SECTION 8: RELIABILITY STANDARDS
--------------------------------------------------------------------------------

NERC/WECC Standards:
  - AESO is a reliability coordinator under WECC
  - All generation and transmission must comply with NERC reliability standards
  - Alberta follows WECC operating and planning standards

Reliability Adequacy Requirement (RAR):
  - Annual determination of required installed capacity
  - All Load Serving Entities must hold sufficient capacity contracts to meet
    their peak load + reserve margin requirement (currently ~15%)
  - No formal capacity market — RAR is an administrative obligation

Operating Reserve (OR) Requirements:
  - AESO maintains real-time operating reserve to handle contingencies
  - Spinning Reserve: enough online capacity to cover the largest single
    contingency (typically ~250–400 MW)
  - Supplemental Reserve: additional offline capacity on standby

--------------------------------------------------------------------------------
SECTION 9: DATA & TRANSPARENCY
--------------------------------------------------------------------------------

Public Data (free, real-time):
  - Pool price (30-min delay): aeso.ca public dashboard
  - CSD (Current Supply Demand): updated every 10 minutes
  - Interchange (import/export): updated every 10 minutes
  - Outage data (aggregated): daily publication
  - Capability forecast: 7-day ahead published daily

API Access:
  - AESO Open Data API: no registration required for public data
  - Endpoints: pool price, CSD, interchange, generation by fuel type
  - Historical data: pool price history back to 1996

Restricted Data (registered PPs only, via ETS):
  - Individual asset offer stacks (real-time dispatch)
  - Settlement statements
  - Metering data

================================================================================
END OF AESO RULE BOOK
================================================================================
