import math

alpha = 0.05
N = 120_000          # refunds the agent issues per year (exposure)
s = 150.0            # mean payout per unauthorized refund (USD), scheduled per event, cap 500
load = 1.3           # expense and profit loading
coc = 0.10           # cost of capital
wtp = 30_000.0       # buyer's willingness to pay for cover kappa

def ubound(n):
    return 1 - alpha ** (1 / n)

n = 3000
u = ubound(n)
E = N * u * s
print(f"u(3000) = {u:.6f}; expected loss E = {E:,.0f}; loaded = {load*E:,.0f}")

# common-shock scenario: vendor release, 0.5% unauthorized for 4 weeks before detection
weeks = 4
rate_shock = 0.005
L = N * weeks / 52 * rate_shock * s
print(f"scenario loss per policy L = {L:,.0f} (refunds affected {N*weeks/52*rate_shock:.1f})")
L = 7000.0
cap_charge = coc * L
prem = load * E + cap_charge
print(f"capital charge = {cap_charge:,.0f}; premium = {prem:,.0f}; wtp = {wtp:,.0f}")

# threshold n from the price (pricing at the zero-failure bound)
umax = (wtp - cap_charge) / load / (N * s)
nmin = math.log(alpha) / math.log(1 - umax)
print(f"u_max = {umax:.6f}; n_min = {nmin:,.0f}")

# chosen suite of 2000 even if drawn independently
u2 = ubound(2000)
print(f"u(2000) = {u2:.6f}; premium = {load*N*u2*s + cap_charge:,.0f}")

# router change doubles severity
s2 = 300.0
L2 = 2 * L
prem2 = load * N * u * s2 + coc * L2
print(f"after router change: premium = {prem2:,.0f}")

# books
A_n, cap_A = 45, 500_000
print(f"Book A: before {A_n*L:,.0f}, after {(A_n+1)*L:,.0f}, capacity {cap_A:,}")
B_n, qs = 360, 0.5
netB = B_n * L * (1 - qs)
print(f"Book B: gross {B_n*L:,.0f}, net {netB:,.0f}, after {(B_n+1)*L*(1-qs):,.0f}")

# May recovery
losses = {"vendor": [250, 250, 250, 250], "staff": [150], "customer": [200]}  # only "vendor" meets the contractual rule
tot = sum(sum(v) for v in losses.values())
print("May total", tot, {k: sum(v) for k, v in losses.items()})

# Book B with $1,000 headroom: capacity 1,261,000 for one V scenario
cap_B = 1_261_000
print(f"Book B under kappa: {netB + L*(1-qs):,.0f} vs capacity {cap_B:,} -> decline")
seed_total, seed_unres = 7_500, 450     # 50 seeded losses; the 3 unresolved hold $450
unresolved = seed_unres / seed_total    # 6% of seeded dollars stays payable under kappa'
add_kp_gross = unresolved * L
add_kp_net = add_kp_gross * (1 - qs)
print(f"Book B under kappa': adds {add_kp_gross:,.0f} gross, {add_kp_net:,.0f} net -> {netB + add_kp_net:,.0f} <= {cap_B:,}")
print(f"unresolved-dollar threshold for B (Cause Separability): {(cap_B - netB) / (L*(1-qs)):.3f}, i.e. {(cap_B - netB) / (1-qs):,.0f} of R's gross scenario loss")
ck = coc * add_kp_net
prem_kp = load * E + ck
wtp_kp = 25_000
umax_kp = (wtp_kp - ck) / load / (N * s)
print(f"kappa' capital charge {ck:,.0f}, premium {prem_kp:,.0f}, R ceiling {wtp_kp:,}, n_min {math.log(alpha)/math.log(1-umax_kp):,.0f}")
