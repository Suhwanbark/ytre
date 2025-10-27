from datetime import datetime
from typing import List, Dict

def generate_daily_stock_news_summary_prompt(
    stock_ticker: str, 
    stock_name: str,
    overview_product: str,
    strategy_market_ops: str,
    headlines: List[str],
    bodies: List[str],
    date: datetime,
):
    prompt = f"""
        Your objective is to summarize the content of the financial news articles related to the '{stock_ticker}, {stock_name}'. Follow the #RULES stated below for the best practice

        # RULES:
        1. You are provided INFORMATION which includes the overview of product and strategy market operations of '{stock_ticker}, {stock_name}'.
        2. You are provided several ARTICLEs which is related to '{stock_ticker}, {stock_name}'.
        3. The following financial ARTICLEs may or may not discuss about the '{stock_ticker}, {stock_name}'.
        4. Given the INFORMATION of '{stock_ticker}, {stock_name}', please summarize ARTICLEs only based on the fact related to the past, present, and future circumstance of '{stock_ticker}, {stock_name}'.
        5. Although the ARTICLE may not discuss about the '{stock_ticker}, {stock_name}', the ARTICLE can be related to the '{stock_ticker}, {stock_name}' in the following aspects:
            - broader impact on the product or service related to the '{stock_ticker}, {stock_name}'.
            - rival company developing or offering a comparable product
            = cooperative company collaborating or offering a complementary product or service
        5. Please ignore the wierd format of the ARTICLE
        6. The summary should include a recap of the ARTICLE related to {stock_ticker}, {stock_name}, along with a clear rationale explaining its relevance.
        7. Output only the summary. Do not include any additional information but summary of the recent news related to '{stock_ticker}, {stock_name}'.
        8. If the day (e.g. Monday, Tuesday, etc,.) exists in the sentence, specify the date (e.g. April 22, 2024, April 23, 2024) by considering that the article is published on '{date.strftime('%Y-%m-%d')}'
        9. If the month (e.g. June, July, etc,.) is contained in the sentence, specify the year (e.g. June, 2024) by considering that the article is published on '{date.strftime('%Y-%m')}'

        # INFORMATION of {stock_ticker}, {stock_name}:
        1. Overview Product: {overview_product}
        2. Strategy Market Ops: {strategy_market_ops}
    """

    for i, (headline, body) in enumerate(zip(headlines, bodies)):
        prompt += f"""
            # ARTICLE {i+1}:
            # ARTICLE {i+1} HEADLINE:
            {headline}

            # ARTICLE {i+1} BODY:
            {body}
        """
    return "\n".join([i.strip() for i in prompt.split("\n")]).strip()


def generate_commentary_prompt_for_daily_stock_news_summary(
    stock_ticker: str, 
    stock_name: str,
    news_list: Dict[datetime, str],
):
    prompt = f"""
        #DESCRIPTION:
        1. The section under #Daily Summary has multiple subsections covering the different days.
        1-1. #Daily Overview (DATE) provides a summary of news reported during that timeframe, including relevance and rationale in relation to ‘{stock_ticker}, {stock_name}’.
    """
    
    date_list = sorted(news_list.keys())
    
    for date in date_list:
        prompt += f"""
            
            #Daily Overivew for {stock_ticker} ({date.strftime("%Y-%m-%d")})
            {news_list[date]}
        """
    return "\n".join([i.strip() for i in prompt.split("\n")]).strip()
