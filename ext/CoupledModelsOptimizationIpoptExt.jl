module CoupledModelsOptimizationIpoptExt

using CoupledModels
using OptimizationIpopt

CoupledModels._default_optimizer() =
    IpoptOptimizer(; hessian_approximation = "limited-memory")

end
