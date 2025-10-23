from pydantic_ai import Agent
from pydantic_ai.models.google import GoogleModel, GoogleModelSettings
from pydantic_ai.providers.google import GoogleProvider
from pydantic_graph import Graph, GraphRunContext, End, BaseNode
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv
from risk_analysis import risk_analysis
from yf_tools import YFinanceTools
import asyncio
from dataclasses import dataclass
from typing import ClassVar

load_dotenv("./.env")

class Config(BaseSettings):
    GEMINI_API_KEY: str
    GEMINI_MODEL_NAME: str
    TEMPERATURE: float

class PortfolioDetails(BaseModel):
    symbols: list[str] = Field(description="List of stock symbols", default_factory=list)
    weights: list[float] = Field(description="Corresponding weights for each stock symbol", default_factory=list)
    risk_free_rate: float = Field(description="Risk-free rate for calculations", default=0.04)
    benchmark_symbol: str = Field(description="Benchmark stock symbol", default="^GSPC")

class AnalyzedStockDetails(BaseModel):
    symbol: str = Field(description="Stock symbol")
    volatility: float = Field(description="Volatility of the stock")
    sharpe_ratio: float = Field(description="Sharpe Ratio of the stock")
    sortino_ratio: float = Field(description="Sortino Ratio of the stock")
    calmer_ratio: float = Field(description="Calmer Ratio of the stock")
    cvar: float = Field(description="Conditional Value at Risk of the stock")
    treynor_ratio: float = Field(description="Treynor Ratio of the stock")
    information_ratio: float = Field(description="Information Ratio of the stock")
    r_squared: float = Field(description="R-squared value against the benchmark")
    skewness: float = Field(description="Skewness of the stock returns")
    kurtosis: float = Field(description="Kurtosis of the stock returns")

class AnalysisState(BaseModel):
    portfolio_raw_data: str 
    analysis_result: list[AnalyzedStockDetails]
    recommendation: str
    advisor_notes: str

class RiskAnalysisAgent(Agent):
    """
    Agent to perform risk analysis on investment portfolios.
    """

    def __init__(self, config: Config, output_type: BaseModel, tools: list):

        """Initialize the RiskAnalysisAgent with Google Model and settings."""

        model_settings = GoogleModelSettings(
            temperature=config.TEMPERATURE,
            max_output_tokens=2500,
        ) # type: ignore

        model = GoogleModel(
            provider=GoogleProvider(api_key=config.GEMINI_API_KEY),
            model_name=config.GEMINI_MODEL_NAME,

        )

        super().__init__(
            model=model,
            model_settings=model_settings,
            output_type=output_type, tools=tools
        )  # type: ignore

@dataclass
class RiskComputingNode(BaseNode[AnalysisState]):
    """Node to compute risk analysis on portfolio stocks."""

    _agent: ClassVar[RiskAnalysisAgent]

    def __post_init__(self):
        """
            Initialize the RiskComputingNode with the RiskAnalysisAgent.
        """
        agent = RiskAnalysisAgent(
            config=Config(),
            output_type=list[AnalyzedStockDetails],
            tools=[YFinanceTools.get_financials, YFinanceTools.get_historical_data, YFinanceTools.get_ticker_info, risk_analysis],
        )

        @agent.system_prompt
        def system_prompt():
            return """
            You are a financial risk analysis expert. Your task is to analyze investment portfolios based on user prompts.
            Use tools to fetch stock data and perform risk analysis using statistical methods.
            Provide detailed risk metrics for each stock in the portfolio, including volatility, Sharpe Ratio, Sortino Ratio, Calmer Ratio, CVaR, Treynor Ratio, Information Ratio, R-squared, Skewness, and Kurtosis.
            Ensure that your analysis is thorough and accurate.
            """
        
        RiskComputingNode._agent = agent


    async def run(self, ctx: GraphRunContext[AnalysisState]) -> "RecommendationNode":

        """Execute risk analysis on the portfolio data.
        Parameters:
            ctx (GraphRunContext[AnalysisState]): The graph run context containing the portfolio data.
            Returns: RecommendationNode: The next node in the graph after analysis.
        """

        portfolio_data = ctx.state.portfolio_raw_data
        analysis_result = await self._agent.run(user_prompt=portfolio_data)
        ctx.state.analysis_result = analysis_result.output

        return RecommendationNode()
    
@dataclass
class RecommendationNode(BaseNode[AnalysisState]):
    """Node to provide recommendations based on risk analysis."""

    _agent: ClassVar[RiskAnalysisAgent]

    def __post_init__(self):
        """
            Initialize the RecommendationNode with the RiskAnalysisAgent.
        """
        agent = RiskAnalysisAgent(
            config=Config(),
            output_type=str,
            tools=[],
        )

        @agent.system_prompt
        def system_prompt():
            return """
            You are a financial advisor. Based on the risk analysis provided, give recommendations for portfolio adjustments.
            Focus on risk mitigation and optimization of returns.
            """

        RecommendationNode._agent = agent

    async def run(self, ctx: GraphRunContext[AnalysisState]) -> "AdvisorNode":
        
        """Execute recommendation generation based on analysis results.
        Parameters:
            ctx (GraphRunContext[AnalysisState]): The graph run context containing the analysis results.
            Returns: AdvisorNode: The next node in the graph after recommendations.
        """

        analysis_results = ctx.state.analysis_result
        recommendation_prompt = f"Based on the following analysis results, provide recommendations: {analysis_results}"
        recommendation = await self._agent.run(user_prompt=recommendation_prompt)
        ctx.state.recommendation = recommendation.output

        return AdvisorNode()

@dataclass
class AdvisorNode(BaseNode[AnalysisState]):
    """Node to provide advisor notes based on recommendations."""

    _agent: ClassVar[RiskAnalysisAgent]

    def __post_init__(self):
        """
            Initialize the AdvisorNode with the RiskAnalysisAgent.
        """
        agent = RiskAnalysisAgent(
            config=Config(),
            output_type=str,
            tools=[],
        )

        @agent.system_prompt
        def system_prompt():
            return """
            You are a financial advisor. Based on the Analysis and Recommendations, provide detailed advisor notes for the client.
            """

        AdvisorNode._agent = agent

    async def run(self, ctx: GraphRunContext[AnalysisState]) -> End[AnalysisState]:
        
        """Execute advisor note generation based on recommendations.
        Parameters:
            ctx (GraphRunContext[AnalysisState]): The graph run context containing the recommendations.
            Returns: End[AnalysisState]: The end node of the graph with final state.
        """

        recommendation = ctx.state.recommendation
        advisor_prompt = f"Based on the following recommendation,\n provide detailed advisor notes: {recommendation}\n analysis: {ctx.state.analysis_result}"
        advisor_notes = await self._agent.run(user_prompt=advisor_prompt)
        ctx.state.advisor_notes = advisor_notes.output

        return End(ctx.state)
    
async def main():
    initial_state = AnalysisState(
        portfolio_raw_data="""
        Analyze the following portfolio of stocks for risk metrics:
        symbol: AAPL, weight: 0.4
        symbol: MSFT, weight: 0.3
        symbol: GOOGL, weight: 0.3
        Benchmark: ^GSPC
        """,
        analysis_result=[],
        recommendation="",
        advisor_notes=""
    )

    graph = Graph(
        nodes=[
            RiskComputingNode(),
            RecommendationNode(),
            AdvisorNode()
        ],
    )

    final_state = await graph.run(start_node=RiskComputingNode(), state=initial_state)

    return final_state.output

if __name__ == "__main__":
    result: AnalysisState = asyncio.run(main())
    result = result.model_dump()
    print("Analysis Result:")
    for stock_detail in result['analysis_result']:
        print(stock_detail)
    print("\nRecommendation:")
    print(result['recommendation'])
    print("\nAdvisor Notes:")
    print(result['advisor_notes'])







