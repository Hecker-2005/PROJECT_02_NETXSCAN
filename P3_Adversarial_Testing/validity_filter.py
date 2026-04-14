import numpy as np

class ValidityFilter:
	""" 
	Hard validity gate for tabular NIDS adversarial samples
	A sample is either VALID or DISCARDED
	"""
	
	def __init__(
		self,
		feature_names,
		immutable_features,
		integer_features,
		non_negative_features,
		dependency_rules,
		# Fix here---------
		scaler
		#------------------
	):
		self.feature_names = feature_names
		self.name_to_idx = {f: i for i, f in enumerate(feature_names)}
		
		self.immutable_idx = [self.name_to_idx[f] for f in immutable_features]
		self.integer_idx = [self.name_to_idx[f] for f in integer_features]
		self.non_negative_idx = [self.name_to_idx[f] for f in non_negative_features]
		
		self.dependency_rules = dependency_rules
		# Fix here----------
		self.scaler = scaler
		#-------------------

	def project(self, x_adv, x_orig):
		"""
		Project x_adv back into the feasible space.
		Transforms out of Z-score space, fixes constraints, and transforms back.
		"""
	# Fix here-----------------------------------------------------------------

		# 1. Invert scaling to physical n/w space (requires 2D array)
		x_adv_raw = self.scaler.inverse_transform(x_adv.reshape(1, -1))[0]
		x_orig_raw = self.scaler.inverse_transform(x_orig.reshape(1, -1))[0]

		# 2. Immutable features: restore original raw values
		for idx in self.immutable_idx:
  			x_adv_raw[idx] = x_orig_raw[idx]
            
        # 3. Enforce non-negativity in raw space (e.g., no negative bytes)
		for idx in self.non_negative_idx:
			if x_adv_raw[idx] < 0:
				x_adv_raw[idx] = 0.0
                
        # 4. Enforce integer-valued features in raw space
		for idx in self.integer_idx:
			x_adv_raw[idx] = round(x_adv_raw[idx])
            
        # 5. Re-scale the projected raw values back to Z-score space for the model
		x_proj = self.scaler.transform(x_adv_raw.reshape(1, -1))[0]
        
		return x_proj
    
	def is_valid(self, x):
		"""
		Strict validity check in physical network space.
		Returns True if sample is semantically valid.
		"""
		# 1. Invert scaling to physical network space
		x_raw = self.scaler.inverse_transform(x.reshape(1, -1))[0]

		# 2. Non-negativity check
		for idx in self.non_negative_idx:
			# Allow tiny floating point precision errors (e.g., -1e-7)
			if x_raw[idx] < -1e-4:
				return False

		# 3. Integer integrity check
		for idx in self.integer_idx:
			# isclose prevents 5.000000001 from being rejected
			if not np.isclose(x_raw[idx], np.round(x_raw[idx]), atol=1e-3):
				return False

		# 4. Dependency rules check (runs on RAW values, e.g., TotalBytes >= ...)
		for rule_fn in self.dependency_rules:
			if not rule_fn(x_raw, self.name_to_idx):
				return False

		return True
	#---------------------------------------------------------------------------------