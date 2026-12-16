# change state of MIM to MAC (month after calving)
import numpy as np
from scipy.integrate import quad
import random
import utility
# Dynamic import based on scenario - modified to support command-line selection
# Default scenario is '2025' if not specified
_scenario = None  # Will be set on first call to set_scenario()
animal_constants = None  # Will be set by set_scenario()

def set_scenario(scenario='2025'):
    """Set the animal constants scenario dynamically.
    
    Args:
        scenario (str): One of '2025', 'OG', 'OB', 'UG', 'UB'
    """
    global animal_constants, _scenario
    
    # Only load if scenario is different or not yet loaded
    if _scenario == scenario and animal_constants is not None:
        return animal_constants
    
    _scenario = scenario
    
    scenario_map = {
        '2025': 'animal_constants_2025',
        '2025_updated': 'animal_constants_2025_updated',
        'OG': 'animal_constants_OG',
        'OB': 'animal_constants_OB',
        'UG': 'animal_constants_UG',
        'UB': 'animal_constants_UB'
    }
    
    if scenario not in scenario_map:
        raise ValueError(f"Unknown scenario: {scenario}. Must be one of {list(scenario_map.keys())}")
    
    module_name = scenario_map[scenario]
    animal_constants = __import__(module_name)
    print(f"Loaded scenario: {scenario} (module: {module_name})")
    return animal_constants

def _ensure_scenario_loaded():
    """Ensure a scenario is loaded. If none set, load default '2025'."""
    global animal_constants
    if animal_constants is None:
        set_scenario('2025')

# Note: No automatic initialization here. 
# Scenario will be set by command-line argument in dqn_learning.py
# or by calling set_scenario() explicitly.

class CowEnv:
    def __init__(self, parity_range, mac_range, mip_range, disease_range):
        """Initialize the environment with allowed state ranges and default state.

        Args:
            parity_range (Sequence[int]): Valid parities that can appear in the state.
            mac_range (Sequence[int]): Allowed months-after-calving values.
            mip_range (Sequence[int]): Allowed months-in-pregnancy values.
            disease_range (Sequence[int]): Allowed disease status flags (typically 0/1).
        """
        self.state = (0, 0, 9, 0, 1.0)  # (parity, mac, mip, disease, production multiplier prod_level)
        self.parameter_a = self.parameter_b = self.parameter_c = None
        self.actions = ['keep', 'replace']
        self.last_event = None  # replacement event of the last step: None, 'voluntary', 'death', 'forced_parity', 'forced_mac'
        self.parity_range = parity_range
        self.mac_range = mac_range
        self.mip_range = mip_range
        self.disease_range = disease_range

    def sample_production_level(self):
        """Draw a persistent per-cow production multiplier prod_level from a truncated normal.

        prod_level scales the whole lactation curve (and hence milk income and feed/DMI).
        It is drawn once when a cow enters the herd and held constant for her life.
        Draws outside [PRODUCTION_MULT_MIN, PRODUCTION_MULT_MAX] are redrawn (a true
        truncated normal), rather than clipped to the bounds.
        """
        _ensure_scenario_loaded()
        mean = animal_constants.PRODUCTION_MULT_MEAN
        sd = animal_constants.PRODUCTION_MULT_SD
        lo = animal_constants.PRODUCTION_MULT_MIN
        hi = animal_constants.PRODUCTION_MULT_MAX
        while True:
            draw = np.random.normal(mean, sd)
            if lo <= draw <= hi:
                return float(draw)

    def reset(self):
        """Sample a random valid state with realistic disease prevalence."""
        # Ensure scenario is loaded before using animal_constants
        _ensure_scenario_loaded()

        # Sample parity, MAC, MIP uniformly
        parity = random.choice(self.parity_range)
        mac = random.choice(self.mac_range)
        mip = random.choice(self.mip_range)

        # FIXED: Sample disease with realistic prevalence
        incidence = animal_constants.MASTITIS_DISEASE_RISK[parity]
        recovery = animal_constants.MASTITIS_RECOVER_RATE
        disease_prevalence = incidence / (incidence + recovery) if (incidence + recovery) > 0 else 0
        disease = 1 if random.random() < disease_prevalence else 0

        # Persistent production level for this cow (exploring starts cover the prod_level range)
        prod_level = self.sample_production_level()
        self.state = (parity, mac, mip, disease, prod_level)

        # Ensure valid state (prod_level does not affect validity)
        while not utility.possible_state2(self.state, self.parity_range, self.mac_range,
                                        self.mip_range, self.disease_range, dnb_min=3, dnb_max=10):
            parity = random.choice(self.parity_range)
            mac = random.choice(self.mac_range)
            mip = random.choice(self.mip_range)
            incidence = animal_constants.MASTITIS_DISEASE_RISK[parity]
            recovery = animal_constants.MASTITIS_RECOVER_RATE
            disease_prevalence = incidence / (incidence + recovery) if (incidence + recovery) > 0 else 0
            disease = 1 if random.random() < disease_prevalence else 0
            self.state = (parity, mac, mip, disease, prod_level)

        return self.state

    def _heifer_month(self):
        """Return the reward and next state for a month occupied by a replacement heifer.

        A voluntary replacement or an on-farm death is assumed to happen at the
        beginning of the month. The replacement springing heifer occupies the stall
        for that month and calves at its end, so the next state is a fresh
        first-parity cow at MAC 1 with a newly drawn production level. Springers
        cannot die or develop CM (DEATH_RATE[0] = 0, MASTITIS_DISEASE_RISK[0] = 0)
        and give no milk, so this month is deterministic apart from that draw.

        Returns:
            tuple[float, tuple[int, int, int, int, float]]: Calf revenue minus the
            heifer's feed cost for the month, and the next state (1, 1, 0, 0, prod_level).
        """
        calf_income = animal_constants.CALF_PRICE
        feed_cost = self.calculate_feed_cost(0, 0, 9, 0)  # springer heifer: fixed 10 kg DM/d
        return calf_income - feed_cost, (1, 1, 0, 0, self.sample_production_level())

    def step(self, action):
        """Advance the environment one month based on the action.

        Args:
            action (str): Either 'keep' or 'replace'.

        Sets self.last_event to the replacement event of this step (None if the
        cow stays): 'voluntary', 'death', 'forced_parity' (parity 12 at calving)
        or 'forced_mac' (MAC 20 reached). Evaluation code reads it to classify
        replacements and to count the replacement heifer's month.

        Returns:
            tuple[tuple[int, int, int, int], float]: Next state and scalar reward.
        """
        # Ensure scenario is loaded before using animal_constants
        _ensure_scenario_loaded()
        self.last_event = None
        
        slaughter_income = 0
        calf_income = 0
        milk_income = 0
        breed_cost = 0
        treatment_cost = 0
        feed_cost = 0
        parity, mac, mip, disease, prod_level = self.state
        # print("state:", parity, mac, mip, disease, prod_level)

        if action == 'replace':
            # Replacement at the beginning of the month: the culled cow is sold for slaughter and the
            # replacement heifer occupies the stall this month, calving at its end (see _heifer_month).
            slaughter_income = self.calculate_slaughter_income(parity, disease)
            heifer_reward, self.state = self._heifer_month()
            reward = slaughter_income - animal_constants.REPLACEMENT_COST + heifer_reward
            self.last_event = 'voluntary'
            # print(">replace")
            # print("slaughter_income:", slaughter_income, "replacement_cost", animal_constants.REPLACEMENT_COST )
        else: # 'keep' 
            next_parity = parity # by default, parity does not change, unless mip == 9
            next_mac = 0
            next_mip = 0
            next_mip = 0
            next_disease = 0
            # death
            if self.death_status(parity, disease): # died
                # print(">keep died")
                # Death at the beginning of the month, on the same timeline as a voluntary replacement:
                # no slaughter income, and the replacement heifer occupies the stall this month.
                slaughter_income = 0 # it's 0 because it is a dead cow
                heifer_reward, self.state = self._heifer_month()
                reward = slaughter_income - animal_constants.REPLACEMENT_COST + heifer_reward
                self.last_event = 'death'
                # print("slaughter_income:", slaughter_income, "replacement_cost", animal_constants.REPLACEMENT_COST )
            else:
                # milking
                milk_income = self.calculate_milk_income(parity, mac, mip, disease, prod_level)
                next_mac = mac + 1

                # pregnancy status
                if mip == 9: # calving
                    calf_income = animal_constants.CALF_PRICE
                    next_parity = parity + 1
                    next_mac = 1
                    next_mip = 0

                    # --- reaching max Parity check ---
                    # If the cow has reached the maximum parity in the model, she is assumed to be dead after calving and replaced by a new springer.
                    if next_parity > max(self.parity_range):
                        slaughter_income = 0
                        treatment_cost = animal_constants.MASTITIS_TREATMENT_COST_PER_MONTH if disease == 1 else 0 # CM treatment in this final month
                        feed_cost = self.calculate_feed_cost(parity, mac, mip, disease, prod_level) # assume the culling happen at the end of the month, so we still need to pay feed cost for this month
                        reward = (milk_income + calf_income + slaughter_income # only calf income is non-zero, because this old cow is currently dry and  dead after calving
                                  - treatment_cost - animal_constants.REPLACEMENT_COST - feed_cost)
                        self.last_event = 'forced_parity'
                        self.state = (0, 0, 9, 0, self.sample_production_level())  # replaced by a new springer
                        return self.state, reward
                elif mip == 0: # breeding
                    if mac>=3 and mac<=10: # DNB = 10 month
                        breed_cost = animal_constants.BREED_COST_PER_INSEM  
                        if self.breed_success(parity, mac, disease) == True:
                            next_mip = 1
                        else: 
                            next_mip = 0
                else: # keep pregnancy
                    next_mip = mip + 1

                # Disease affect slaughter income (in calculate_slaughter_income() function), milk income (in calculate_milk_production() function), breed success (in breed() function), and treatment_cost 
                if disease == 1: # when the cow is sick
                    treatment_cost = animal_constants.MASTITIS_TREATMENT_COST_PER_MONTH
                    if random.uniform(0, 1) < animal_constants.MASTITIS_RECOVER_RATE:
                        next_disease = 0 # recovered from disease
                    else:
                        next_disease = 1 # remain sick
                else:
                    if random.uniform(0, 1) < animal_constants.MASTITIS_DISEASE_RISK[parity]:
                        next_disease = 1 # become sick
                    else:
                        next_disease = 0 #remain healthy
                
                # reaching max MAC check (2 cases: dead after max MAC if already max parity; alive but replaced after max MAC if not yet max parity)
                if next_mac > max(self.mac_range):
                    if parity == max(self.parity_range): # if the cow has already reached max parity, she is assumed to be dead after max MAC and replaced by a new springer
                        slaughter_income = 0
                        feed_cost = self.calculate_feed_cost(parity, mac, mip, disease, prod_level) # assume the culling happen at the end of the month, so we still need to pay feed cost for this month
                        reward = (milk_income + calf_income + slaughter_income # only milk income is non-zero, because this old cow is currently non-pregnant and milking and dead after MAC > max MAC
                                    - treatment_cost - animal_constants.REPLACEMENT_COST - feed_cost)
                        self.last_event = 'forced_mac'
                        self.state = (0, 0, 9, 0, self.sample_production_level())  # replaced by a new springer
                        return self.state, reward
                    else: # if the cow has not yet reached max parity, she is assumed to be alive but replaced by a new springer after max MAC 
                        slaughter_income = self.calculate_slaughter_income(parity, disease) 
                        feed_cost = self.calculate_feed_cost(parity, mac, mip, disease, prod_level) # assume the culling happen at the end of the month, so we still need to pay feed cost for this month
                        reward = (milk_income + calf_income + slaughter_income
                                    - treatment_cost - animal_constants.REPLACEMENT_COST - feed_cost)
                        self.last_event = 'forced_mac'
                        self.state = (0, 0, 9, 0, self.sample_production_level())  # replaced by a new springer
                        return self.state, reward

                feed_cost = self.calculate_feed_cost(parity, mac, mip, disease, prod_level) # assume the culling happen at the end of the month, so we still need to pay feed cost for this month
                reward = milk_income + calf_income - breed_cost - treatment_cost - feed_cost
                self.state = (next_parity, next_mac, next_mip, next_disease, prod_level)  # cow kept: production level prod_level persists
                # print(">keep not died")
                # print("milk income:", milk_income, "calf_income:", calf_income, "breed_cost", breed_cost, "treatment_cost",treatment_cost)
        # print("one reward:", reward)
        return self.state, reward
            

    def render(self):
        """Print the current state tuple for quick inspection.

        Returns:
            None
        """
        print(f"Current state: {self.state}")

    def assign_woods_parameters(self, parity):
        """Return Woods curve parameters appropriate for the current parity.

        Args:
            parity (int): Current parity of the cow.

        Returns:
            tuple[float, float, float]: Parameters (a, b, c) for the Woods curve.
        """
        if parity <= 3:
            self.parameter_a = animal_constants.WOODS_PARAMETERS[0][parity-1]
            self.parameter_b = animal_constants.WOODS_PARAMETERS[1][parity-1]
            self.parameter_c = animal_constants.WOODS_PARAMETERS[2][parity-1]
        else: 
            self.parameter_a = animal_constants.WOODS_PARAMETERS[0][-1]
            self.parameter_b = animal_constants.WOODS_PARAMETERS[1][-1]
            self.parameter_c = animal_constants.WOODS_PARAMETERS[2][-1]
        return self.parameter_a, self.parameter_b, self.parameter_c
    
    def get_y_values_wood_curve(self, t, parameter_a, parameter_b, parameter_c):
        """Compute the Woods curve estimated milk production (kg/d) at time t for supplied parameters.

        Args:
            t (float): Day in milk.
            parameter_a (float): Woods parameter a.
            parameter_b (float): Woods parameter b.
            parameter_c (float): Woods parameter c.

        Returns:
            float: Milk production value (kg/d) at day t.
        """
        return parameter_a * np.power(t, parameter_b) * np.exp(-1 * parameter_c * t)

    def calc_integral_wood_curve(self, t1, t2, parameter_a, parameter_b, parameter_c):
        """Integrate the Woods curve between days t1 and t2 to estimate monthly milk.

        Args:
            t1 (float): Start day of integration window.
            t2 (float): End day of integration window.
            parameter_a (float): Woods parameter a.
            parameter_b (float): Woods parameter b.
            parameter_c (float): Woods parameter c.

        Returns:
            float: Integrated production between t1 and t2.
        """
        result, _ = quad(self.get_y_values_wood_curve, t1, t2, args=(parameter_a, parameter_b, parameter_c))
        return result

    def calculate_monthly_milk_production(self, parity, mac, mip, disease, prod_level=1.0):
        """Estimate monthly milk production using Woods curve. Discounts for disease if applicable.
        Scaled by the persistent per-cow production multiplier prod_level (default 1.0 = average cow).

        Args:
            parity (int): Cow parity.
            mac (int): Month after calving.
            mip (int): Month in pregnancy.
            disease (int): Disease indicator (0 healthy, 1 sick).
        Returns:
            float: Estimated monthly milk production (kg/month).
        """
        if mac == 0 or mip == 8 or mip == 9: # springer or dry cow (month 8 and 9, DIM = 240-270)
            return 0
        self.parameter_a, self.parameter_b, self.parameter_c = self.assign_woods_parameters(parity)
        dim = (mac-1)*30 + 1
        milk_production = self.calc_integral_wood_curve(dim, dim+30, self.parameter_a, self.parameter_b, self.parameter_c)
        if parity>=4:
            milk_factor = animal_constants.MILK_PRODUCTION_DISCOUNT_FACTOR_FROM_P3_DICTIONARY[parity]
            milk_production *= milk_factor
        if disease == 1:
            milk_production *= animal_constants.MASTITIS_SICK_MILK_PRODUCTION_MULTIPLIER
        milk_production *= prod_level  # persistent per-cow production multiplier
        return milk_production

    def calculate_milk_income(self, parity, mac, mip, disease, prod_level=1.0):
        """Calculate milk income for given parity, MAC, and disease status.

        Args:
            parity (int): Cow parity.
            mac (int): Month after calving.
        Returns:
            float: Estimated milk income for the month.
        """
        milk_production = self.calculate_monthly_milk_production(parity, mac, mip, disease, prod_level)
        milk_income = milk_production*2.2/100 * animal_constants.MILK_PRICE
        return milk_income

    def _estimate_daily_dmi(self, parity, mac, mip, disease, prod_level=1.0):
        """Return daily DMI (kg/d) using milk, body weight, and weeks in milk."""
        if parity == 0:  # heifer springer
            return 10 # springer heifer, last month before calving: Hayirli et al. 2003 (https://doi.org/10.3168/jds.S0022-0302(03)73762-X), DMI (% BW) = 1.713 - 0.688*exp(0.344*t), t = days pregnant - 280; mean over the last 30 d = 1.65% BW, x 607 kg = 10.0 kg/d

        monthly_milk = self.calculate_monthly_milk_production(parity, mac, mip, disease, prod_level)
        avg_milk_per_day = monthly_milk / 30.0
        metabolic_bw = self.get_body_weight(parity) ** 0.75
        dim_start = (mac - 1) * 30 + 1
        dim_end = mac * 30
        avg_dim = (dim_start + dim_end) / 2.0
        weeks_in_milk = avg_dim / 7.0
        return (0.372 * avg_milk_per_day + 0.0968 * metabolic_bw) * (1 - np.exp(-0.192 * (weeks_in_milk + 3.67)))
    
    def get_monthly_dmi(self, parity, mac, mip, disease, prod_level=1.0):
        """Estimate monthly dry matter intake (kg/month) for the given state."""
        return self._estimate_daily_dmi(parity, mac, mip, disease, prod_level) * 30.0

    def calculate_feed_cost(self, parity, mac, mip, disease, prod_level=1.0):
        """Estimate monthly feed cost based on DMI and feed price.

        Args:
            parity (int): Cow parity.
            mac (int): Month after calving.
            mip (int): Month in pregnancy.
            disease (int): Disease indicator (0 healthy, 1 sick).  
        Returns:
            float: Estimated monthly feed cost.
        """
        monthly_dmi = self.get_monthly_dmi(parity, mac, mip, disease, prod_level)
        feed_cost = monthly_dmi * animal_constants.FEED_COST
        return feed_cost
    
    def breed_success(self, parity, mac, disease):
        """Stochastically determine whether breeding succeeds given parity, MAC, and disease.

        Args:
            parity (int): Current parity of the cow.
            mac (int): Month after calving.
            disease (int): Disease indicator (0 healthy, 1 sick).

        Returns:
            bool: True if breeding succeeds, False otherwise.
        """
        random_num = random.uniform(0, 1)
        health_success_rate = max(0, animal_constants.CONCEPTION_RATE[parity] - (mac-3)*animal_constants.CONCEPTION_RATE_DROP)
        sick_success_rate = health_success_rate*animal_constants.MASTITIS_SICK_CONCEPTION_RATE_MULTIPLIER 
        if disease == 0:
            return True if random_num < health_success_rate else False
        else: 
            return True if random_num < sick_success_rate else False 
    
    def get_body_weight(self, parity):
        """Estimate body weight based on parity.

        Args:
            parity (int): Cow parity.

        Returns:
            float: Estimated body weight in kg.
        """
        if parity == 0 or parity == 1:
            bw = 0.82 * animal_constants.MANUTURE_BODY_WEIGHT
        elif parity == 2:
            bw = 0.92 * animal_constants.MANUTURE_BODY_WEIGHT
        else:
            bw = animal_constants.MANUTURE_BODY_WEIGHT
        return bw
    
    def calculate_slaughter_income(self, parity, disease): 
        """Compute slaughter value based on parity-specific body weight and disease status.

        Args:
            parity (int): Cow parity.
            disease (int): Disease indicator (0 healthy, 1 sick).

        Returns:
            float: Expected slaughter income for the cow.
        """
        bw = self.get_body_weight(parity)
        return bw * animal_constants.SLAUGHTER_PRICE if disease == 0 else bw * animal_constants.SLAUGHTER_PRICE * animal_constants.MASTITIS_SICK_SLAUGHTER_PRICE_MULTIPLIER 

    def death_status(self, parity, disease):
        """Randomly determine whether the cow dies this month based on parity and disease.

        Args:
            parity (int): Cow parity.
            disease (int): Disease indicator (0 healthy, 1 sick).

        Returns:
            bool: True if the cow dies this month, otherwise False.
        """
        random_num = random.uniform(0, 1)
        if disease == 0: #healthy
            if random_num < animal_constants.DEATH_RATE[parity]/100:
                return True
            else:
                return False
        else: 
            if random_num < animal_constants.MASTITIS_SICK_DEATH_RATE_MULTIPLIER*animal_constants.DEATH_RATE[parity]/100:
                return True
            else:
                return False
    
