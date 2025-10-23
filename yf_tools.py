from yfinance import Ticker
import logging
from functools import wraps

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def logger_info(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger.info(f"Executing {func.__name__} with args: {args}, kwargs: {kwargs}")
        result = func(*args, **kwargs)
        logger.info(f"{func.__name__} executed successfully")
        return result
    return wrapper

class YFinanceTools:
    @staticmethod
    @logger_info
    def get_ticker_info(ticker_symbol):
        """
        Fetches and returns the information of a given ticker symbol using yfinance.

        Parameters:
        ticker_symbol (str): The ticker symbol to fetch information for.

        Returns:
        dict: A dictionary containing the ticker information.
        """
        ticker = Ticker(ticker_symbol)
        return ticker.info
    
    @staticmethod
    @logger_info
    def get_historical_data(ticker_symbol, period='1y', interval='1d'):
        """
        Fetches and returns the historical market data of a given ticker symbol.

        Parameters:
        ticker_symbol (str): The ticker symbol to fetch historical data for.
        period (str): The period over which to fetch data (default is '1mo').
        interval (str): The data interval (default is '1d').

        Returns:
        DataFrame: A pandas DataFrame containing the historical market data.
        """
        ticker = Ticker(ticker_symbol)
        return ticker.history(period=period, interval=interval)['Close'].to_list()
    
    @staticmethod
    @logger_info
    def get_financials(ticker_symbol):
        """
        Fetches and returns the financial statements of a given ticker symbol.

        Parameters:
        ticker_symbol (str): The ticker symbol to fetch financial statements for.

        Returns:
        DataFrame: A pandas DataFrame containing the financial statements.
        """
        ticker = Ticker(ticker_symbol)
        return ticker.financials

