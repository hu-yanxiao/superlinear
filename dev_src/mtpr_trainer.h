/*   This software is called MLIP for Machine Learning Interatomic Potentials.
 *   MLIP can only be used for non-commercial research and cannot be re-distributed.
 *   The use of MLIP must be acknowledged by citing approriate references.
 *   See the LICENSE file for details.
 */

#ifndef MLIP_MTPR_TRAINER_H
#define MLIP_MTPR_TRAINER_H

#include "../src/common/stdafx.h"
#include "non_linear_regression.h"
#include "mtpr.h"
#include "optimizer_checkpoint.h"
#include "../src/common/bfgs.h"
#include "../src/common/lbfgs.h"
#include <vector>

#ifdef MLIP_MPI
#include <mpi.h>
#endif

class MTPR_trainer : public NonLinearRegression
{
public:
	struct TrainErrorSummary {
		double energy_mae_mev_atom = 0.0;
		double energy_rmse_mev_atom = 0.0;
		double force_mae_mev_a = 0.0;
		double force_rmse_mev_a = 0.0;
		double stress_mae_ev = 0.0;
		double stress_rmse_ev = 0.0;
	};

private:
	//LINEAR REGRESSION
	double* quad_opt_matr = nullptr;					// Pointer to "active" (either equals Mtrx1 or Mtrx2) SLAE matrix (which is modified and being solved) of least squres minimization problem A*A^T = b*A^T 
	double* quad_opt_vec = nullptr;						// Pointer to "active" (either equals RightPart1 or RightPart2) SLAE right part (which is modified and being solved) of least squres minimization problem A*A^T = b*A^T 
	double quad_opt_scalar = 0.;								// Scalar value in least squares minimization problem A*A^T = b*A^T (Not needed in most scenarios)
	int quad_opt_eqn_count = 0;								// Number of equation in overdetermined system
	int quad_opt_allocated_n = 0;
		std::vector<double> lin_force_block_;
		std::vector<double> lin_force_rhs_;
		std::vector<double> lin_stress_block_;
		std::vector<double> lin_stress_rhs_;
		std::vector<double> lin_energy_cmpnts_;
		std::vector<double> lin_projected_row_;
		std::vector<double> lin_active_row_;
		std::vector<int> linear_solve_columns_;
		std::vector<int> linear_solve_full_to_active_;

	Array2D inv_hessian;
	bool have_hess = false;								//is hessian currently approximated

	MLMTPR* p_mlmtpr = nullptr;
	BFGS bfgs;
	LBFGS lbfgs;
	double bfgs_f;
	Array1D bfgs_g;
	TrainErrorSummary last_train_error_summary_;
	bool have_last_train_error_summary_ = false;
	sus2::BestAcceptedCheckpoint best_accepted_checkpoint_;
	std::string resolved_best_checkpoint_path_;
	bool existing_best_checkpoint_prepared_ = false;
	bool HasFixedAtomicEnergies() const;
	void ValidateFixedAtomicEnergies() const;
	double FixedAtomicEnergySum(const Configuration& cfg) const;
		void ApplyFixedAtomicEnergyGauge(int n);
		bool LinearColumnActiveForStage(int column) const;
		void ReleaseLinearWorkspace();
		void PrepareLinearSolveColumns(bool readout_residual_only = false);
		int LinearSolveColumnCount() const;
		int LinearSolveActiveIndex(int column) const;
		bool LinearSolveColumnActive(int column) const;
		bool CoeffActiveForStage(int coeff_index) const;
		double LinearColumnCurrentCoeff(int column) const;
		void ProjectLinearRowToActive(const double* full_row, int full_stride, double& rhs, double* active_row);
		void BuildReadoutResidualRow(const double* full_row,
		                             int full_stride,
		                             double reference_value,
		                             double predicted_value,
		                             double& rhs,
		                             double* active_row) const;
		struct ScalarHeadQuadratic {
			std::vector<double> matrix;
			std::vector<double> rhs;
			double constant = 0.0;
			long long global_config_count = 0;
		};
		ScalarHeadQuadratic BuildScalarHeadQuadratic(
			std::vector<Configuration>& training_set,
			const std::vector<Neighborhoods>* neighborhoods,
			const std::string& context);
		void CacheScalarHeadMetric(
			const ScalarHeadQuadratic& quadratic,
			const std::vector<Configuration>& training_set);
		bool LoadCachedScalarHeadMetric(
			const std::vector<Configuration>& training_set,
			std::vector<double>& metric);
		std::vector<double> scalar_head_metric_cache_;
		std::vector<double> scalar_head_metric_reference_;
		std::vector<double> scalar_head_metric_linear_mults_;
		std::vector<double> scalar_head_metric_objective_signature_;
		std::string scalar_head_metric_weighting_;
		const std::vector<Configuration>* scalar_head_metric_training_set_ = nullptr;
		std::size_t scalar_head_metric_local_config_count_ = 0;
		int scalar_head_metric_force_loss_kind_ = -1;
		int scalar_head_metric_cache_count_ = 0;
#ifdef MLIP_MPI
	MPI_Comm train_comm_ = MPI_COMM_WORLD;
	bool train_comm_owned_ = false;
	bool train_rank_active_ = true;
	bool train_comm_is_world_ = true;
	int train_rank_ = 0;
	int train_size_ = 1;
#endif

public:
	std::string curr_pot_name="";
	std::string best_pot_name="";
	std::string bfgs_trace_file="";
	int max_step_count = 2000;
	double linstop = 1e-8;
	int random_perturb = 0;
        bool do_lin=true;
	bool do_lin_rescale = false;
	int do_lin_step_limit = 1000;
	int do_lin_frequency = 50;
	bool freeze_scal_coeffs = false;
	bool freeze_radial_shifts = false;
	std::string trainable_groups; // Complete adaptive-model coefficient allowlist.
	std::string directional_terms; // Canonical Effect optimizer subset, empty keeps the native layout.
	std::string optimizer_kind = "bfgs";
	std::string bfgs_line_search = "wolfe";
	std::string radial_parameterization = "physical";
	std::string bfgs_coordinate_normalization = "none";
	bool adaptive_pytorch_profile = false;
	// Fixed, foldable training coordinates; not part of the potential evaluation.
	std::vector<double> adaptive_pytorch_physical_scales;
	void PrepareAdaptivePytorchTraining(
		std::vector<Configuration>& training_set,
		const std::vector<Neighborhoods>* neighborhoods,
		bool fresh, unsigned seed);
	int bfgs_coordinate_probes = 4;
	double bfgs_coordinate_floor = 1.0e-6;
	int lbfgs_history_size = 20;
	double lbfgs_curvature_tolerance = 1.0e-10;
	double lbfgs_damping_threshold = 0.2;
	double lbfgs_armijo_c1 = 1.0e-4;
	double lbfgs_initial_step = 1.0;
	double lbfgs_step_growth = 1.5;
	enum TwoLayerResidualStage {
		kResidualStageFull = 0,
		kResidualStageE0 = 1,
		kResidualStageE1 = 2
	};
	int two_layer_residual_stage = kResidualStageFull;
	MTPR_trainer(MLMTPR* _p_mlip,						// Constructor requires MTP basis
						double opt_en_coeff = 1.0,				//	Optional parameters are the weights coeficients of energy, forces and stresses equations in minimization problem
						double opt_fr_coeff = 1.0,
						double opt_st_coeff = 1.0,
						double _wgt_rel_forces = 0.0,
						double OptCnCoeff = 1.0e-6,
						std::string _curr_pot_name = "",
						int _norm_by_forces=0,
						int _random_perturb=0) :
		NonLinearRegression(_p_mlip, 
							opt_en_coeff, 
							opt_fr_coeff, 
							opt_st_coeff, 
							_wgt_rel_forces, 
							OptCnCoeff)
	{
		p_mlmtpr = _p_mlip;
		// A nonlinear continuation may never request a normal matrix.
		PrepareLinearSolveColumns();
		curr_pot_name = _curr_pot_name;
		norm_by_forces = _norm_by_forces;
		random_perturb = _random_perturb;
		bfgs_g.resize(p_mlmtpr->CoeffCount());
	};
	~MTPR_trainer();
	const TrainErrorSummary& LastTrainErrorSummary() const { return last_train_error_summary_; }
	bool HasLastTrainErrorSummary() const { return have_last_train_error_summary_; }
#ifdef MLIP_MPI
	void ConfigureTrainComm(bool has_local_work, int world_rank, int world_size);
	void BroadcastCoeffsWorld(int root_world_rank = 0);
	bool TrainRankActive() const { return train_rank_active_; }
	bool TrainCommIsWorld() const { return train_comm_is_world_; }
	MPI_Comm TrainComm() const { return train_comm_; }
	int TrainRank() const { return train_rank_; }
	int TrainSize() const { return train_size_; }
#else
	void ConfigureTrainComm(bool, int, int) {}
	void BroadcastCoeffsWorld(int = 0) {}
	bool TrainRankActive() const { return true; }
	bool TrainCommIsWorld() const { return true; }
	int TrainRank() const { return 0; }
	int TrainSize() const { return 1; }
#endif

	void LoadWeights(std::ifstream& ifs);						// Load weights in Linear regression from file
        void shift(bool shift_);
	void ClearSLAE(bool readout_residual_only = false);				// Setting SLAE Matrix and right part to zero
	void SymmetrizeSLAE();										// Symmetrization of the SLAE matrix before solving (only upper right part is filled during adding or removing configuration to regression)
	void SolveSLAE();											// Find the corresponding linear coefficients
	void AddToSLAE(Configuration& cfg,
	               double weight = 1,
	               const Neighborhoods* neighborhoods = nullptr,
	               bool readout_residual_only = false);	// Adds configuration to regression SLAE. If weight = -1 removes from regression

	double* ConstructLinHessian();
	void TrainLinear(int prank,
					std::vector<Configuration>& training_set,
					const std::vector<Neighborhoods>* neighborhoods = nullptr,
					const std::string& context = "",
					bool readout_residual_only = false);
	// With every nonlinear coefficient and species-center prefactor fixed,
	// solve the complete scalar-head quadratic used by the Wolfe f/g path:
	// weighted E/F/stress, std/stdd and physical scalar-head L2.  This is an
	// explicit initialization operation; it is never called by legacy paths.
	void TrainScalarHeadFullQuadratic(
			std::vector<Configuration>& training_set,
			const std::vector<Neighborhoods>* neighborhoods = nullptr,
			const std::string& context = "");
        void random_sample(int prank, std::vector<Configuration>& training_set, int max_step, const std::vector<Neighborhoods>* neighborhoods = nullptr);
	#ifndef ALGLIB
		void Train(std::vector<Configuration>& training_set) override; //with Shapeev bfgs
	#else
		void Train2(std::vector<Configuration>& training_set);
	#endif

	
};

#endif // MLIP_MTPR_TRAINER_H
