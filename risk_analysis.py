import numpy as np
from scipy import stats

class RiskAnalysis:
    def __init__(self):
        """
        Initialize the RiskAnalysis with a dataset.

        Parameters:
        data (list or np.ndarray): A list or array of numerical values representing the price of the symbol.

        """
        self.data = None
        self.benchmark_data = None
        self.risk_free_rate = None

    def set_data(self, data: list, benchmark_data: list, risk_free_rate: float):
        """
        Set the data for analysis.

        Parameters:
        data (list or np.ndarray): A list or array of numerical values representing the price of the symbol.
        benchmark_data (list or np.ndarray): A list or array of numerical values representing the benchmark prices.
        risk_free_rate (float): The risk-free rate for calculations.

        """
        self.data = np.array(data)
        self.benchmark_data = np.array(benchmark_data)
        self.risk_free_rate = risk_free_rate

    def compute_volatility(self):
        """
        Compute the volatility (standard deviation) of the dataset.

        Returns:
        float: The standard deviation of the dataset.
        """
        return np.std(self.data)

    def compute_sharpe_ratio(self):
        """
        Compute the Sharpe Ratio of the dataset.

        Returns:
        float: The Sharpe Ratio.
        """
        returns = np.diff(self.data) / self.data[:-1]
        sr = (np.mean(returns)*252 - self.risk_free_rate) / (np.std(returns)*np.sqrt(252)) if np.std(returns) != 0 else 0

    def compute_sortino_ratio(self):
        """
        Compute the Sortino Ratio of the dataset.

        Returns:
        float: The Sortino Ratio.
        """
        returns = np.diff(self.data) / self.data[:-1]
        negative_returns = returns[returns < 0]
        downside_deviation = np.std(negative_returns) * np.sqrt(252) if len(negative_returns) > 0 else 0
        excess_return = (np.mean(returns) * 252) - self.risk_free_rate
        return excess_return / downside_deviation if downside_deviation != 0 else 0
    
    def compute_calmer_ratio(self):
        """
        Compute the Calmer Ratio of the dataset.

        Returns:
        float: The Calmer Ratio.
        """
        returns = np.diff(self.data) / self.data[:-1]
        negative_returns = returns[returns < 0]
        semi_deviation = np.std(negative_returns) if len(negative_returns) > 0 else 0
        excess_return = (np.mean(returns) * 252) - self.risk_free_rate
        return excess_return / semi_deviation if semi_deviation != 0 else 0
    
    def compute_cvar(self, confidence_level=0.95):
        """
        Compute the Conditional Value at Risk (CVaR) of the dataset.

        Parameters:
        confidence_level (float): The confidence level for CVaR calculation.

        Returns:
        float: The CVaR value.
        """
        returns = np.diff(self.data) / self.data[:-1]
        var_threshold = np.percentile(returns, (1 - confidence_level) * 100)
        cvar = np.mean(returns[returns <= var_threshold])
        return cvar
    
    def compute_treynor_ratio(self):
        """
        Compute the Treynor Ratio of the dataset.

        Returns:
        float: The Treynor Ratio.
        """
        beta = self.compute_beta()
        returns = np.diff(self.data) / self.data[:-1]
        excess_return = (np.mean(returns) * 252) - self.risk_free_rate
        return excess_return / beta if beta != 0 else 0
    
    def compute_information_ratio(self):
        """
        Compute the Information Ratio of the dataset.

        Returns:
        float: The Information Ratio.
        """
        active_return = np.mean(self.data - self.benchmark_data)
        tracking_error = np.std(self.data - self.benchmark_data)
        return active_return / tracking_error if tracking_error != 0 else 0
    
    def compute_beta(self):
        """
        Compute the Beta of the dataset against the benchmark.

        Returns:
        float: The Beta value.
        """
        covariance = np.cov(self.data, self.benchmark_data)[0][1]
        benchmark_variance = np.var(self.benchmark_data)
        return covariance / benchmark_variance if benchmark_variance != 0 else 0
    
    def compute_r_squared(self):
        """
        Compute the R-squared value of the dataset against the benchmark.

        Returns:
        float: The R-squared value.
        """
        beta = self.compute_beta()
        benchmark_variance = np.var(self.benchmark_data)
        return (beta ** 2) * benchmark_variance / np.var(self.data) if np.var(self.data) != 0 else 0
    
    def compute_skewness(self):
        """
        Compute the skewness of the dataset.

        Returns:
        float: The skewness value.
        """
        return stats.skew(self.data)
    
    def compute_kurtosis(self):
        """
        Compute the kurtosis of the dataset.

        Returns:
        float: The kurtosis value.
        """
        return stats.kurtosis(self.data)
    


def risk_analysis(data: list, benchmark_data: list, risk_free_rate: float) -> dict:

    """
    Perform a full risk analysis on the dataset.

    Parameters:
    data (list or np.ndarray): A list or array of numerical values representing the price of the symbol.
    benchmark_data (list or np.ndarray): A list or array of numerical values representing the benchmark prices.
    risk_free_rate (float): The risk-free rate for calculations.
    """

    analysis = RiskAnalysis()
    analysis.set_data(data, benchmark_data, risk_free_rate)

    return {
        "volatility": analysis.compute_volatility(),
        "sharpe_ratio": analysis.compute_sharpe_ratio(),
        "sortino_ratio": analysis.compute_sortino_ratio(),
        "calmer_ratio": analysis.compute_calmer_ratio(),
        "cvar": analysis.compute_cvar(),
        "treynor_ratio": analysis.compute_treynor_ratio(),
        "information_ratio": analysis.compute_information_ratio(),
        "r_squared": analysis.compute_r_squared(),
        "skewness": analysis.compute_skewness(),
        "kurtosis": analysis.compute_kurtosis(),
    }

