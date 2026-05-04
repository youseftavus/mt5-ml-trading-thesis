
#property strict

#include <Trade/Trade.mqh>

CTrade trade;



#define REQUIRED_SYMBOL "NAS100"



input int      InpMagic                = 260311;

// Indicators
input int      InpMAPeriod             = 50;
input int      InpRSIPeriod            = 14;
input int      InpATRPeriod            = 14;
input int      InpBBPeriod             = 20;
input double   InpBBDeviation          = 1.25;
input double   InpATRMultiplierSL      = 1.0;

// Risk / execution
input double   InpMaxTotalRiskPct      = 1.0;   // max total risk as % of balance
input int      InpMaxOpenPositions     = 20;     // cap on simultaneously open positions
input int      InpMaxHoldingBars       = 4;    // time-based exit in bars
input bool     InpAllowLong            = true;
input bool     InpAllowShort           = true;
input int      InpSlippagePoints       = 20;

enum ENUM_RR_MODE
{
   RR_1_0 = 10,   // 1:1
   RR_1_5 = 15,   // 1:1.5
   RR_2_0 = 20    // 1:2
};

input ENUM_RR_MODE InpRRMode = RR_2_0;

// Optional ML filter
input bool     InpUseMLFilter          = false;
input double   InpMLThreshold          = 0.39;  

// Logistic regression coefficients
input double InpLR_B0 = -0.5499770942;
input double InpLR_B1_RSI = 0.0748457271;
input double InpLR_B2_ATR = -0.0919869364;
input double InpLR_B3_DistMA = -0.0281404734;
input double InpLR_B4_DistBB = -0.0123687496;

// Feature scaling
input double InpMeanRSI = 45.8576213740;
input double InpStdRSI = 10.8443900410;
input double InpMeanATR = 69.6569974555;
input double InpStdATR = 46.5031385096;
input double InpMeanDistMA = 0.0128816871;
input double InpStdDistMA = 0.0141179676;
input double InpMeanDistBB = 0.0009923270;
input double InpStdDistBB = 0.0037096291;

// Logging
input bool     InpLogToCSV             = true;
input string   InpLogFileName          = "nas100_trade_features_NEW_BASELINE_ML.csv";



int      hMA              = INVALID_HANDLE;
int      hRSI             = INVALID_HANDLE;
int      hATR             = INVALID_HANDLE;
int      hBands           = INVALID_HANDLE;
datetime g_lastBarTime    = 0;

double RRValue()
{
   return ((double)InpRRMode) / 10.0;
}

double Sigmoid(const double x)
{
   return (1.0 / (1.0 + MathExp(-x)));
}

double ZScore(const double x, const double mean, const double stdv)
{
   double d = (stdv == 0.0 ? 1.0 : stdv);
   return ((x - mean) / d);
}

string DirectionToString(const ENUM_ORDER_TYPE type)
{
   if(type == ORDER_TYPE_BUY)
      return "BUY";
   if(type == ORDER_TYPE_SELL)
      return "SELL";
   return "UNKNOWN";
}

string DealTypeToString(const long dealType)
{
   if(dealType == DEAL_TYPE_BUY)
      return "BUY";
   if(dealType == DEAL_TYPE_SELL)
      return "SELL";
   return "OTHER";
}

bool IsNewBar()
{
   datetime t = iTime(_Symbol, PERIOD_M15, 0);
   if(t == 0)
      return false;

   if(t != g_lastBarTime)
   {
      g_lastBarTime = t;
      return true;
   }
   return false;
}

int CountOpenPositionsByMagic()
{
   int count = 0;

   for(int i = PositionsTotal() - 1; i >= 0; --i)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0)
         continue;

      if(!PositionSelectByTicket(ticket))
         continue;

      if(PositionGetString(POSITION_SYMBOL) == _Symbol &&
         PositionGetInteger(POSITION_MAGIC) == InpMagic)
      {
         count++;
      }
   }

   return count;
}

double NormalizePrice(const double price)
{
   return NormalizeDouble(price, _Digits);
}

double NormalizeVolumeToStep(double volume)
{
   double volMin  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double volMax  = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double volStep = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);

   if(volStep <= 0.0)
      return 0.0;

   volume = MathMax(volMin, MathMin(volMax, volume));
   volume = MathFloor(volume / volStep) * volStep;
   volume = NormalizeDouble(volume, 2);

   if(volume < volMin)
      return 0.0;

   return volume;
}

void EnsureCSVHeader()
{
   if(!InpLogToCSV)
      return;

   if(!FileIsExist(InpLogFileName, FILE_COMMON))
   {
      int h = FileOpen(InpLogFileName,
                       FILE_WRITE | FILE_CSV | FILE_COMMON | FILE_ANSI,
                       ';');

      if(h == INVALID_HANDLE)
         return;

      FileWrite(h,
                "event",
                "time",
                "symbol",
                "direction",
                "accepted",
                "deal_ticket",
                "position_id",
                "volume",
                "price",
                "sl",
                "tp",
                "rr",
                "ma",
                "rsi",
                "atr",
                "bb_upper",
                "bb_lower",
                "dist_ma",
                "dist_bb",
                "ml_prob",
                "profit",
                "reason");

      FileClose(h);
   }
}

void AppendCSV(const string eventType,
               const datetime when,
               const string direction,
               const bool accepted,
               const ulong dealTicket,
               const long positionId,
               const double volume,
               const double price,
               const double sl,
               const double tp,
               const double rr,
               const double ma,
               const double rsi,
               const double atr,
               const double bbUpper,
               const double bbLower,
               const double distMA,
               const double distBB,
               const double mlProb,
               const double profit,
               const string reason)
{
   if(!InpLogToCSV)
      return;

   int h = FileOpen(InpLogFileName,
                    FILE_READ | FILE_WRITE | FILE_CSV | FILE_COMMON | FILE_ANSI,
                    ';');

   if(h == INVALID_HANDLE)
      return;

   FileSeek(h, 0, SEEK_END);

   FileWrite(h,
             eventType,
             TimeToString(when, TIME_DATE | TIME_MINUTES),
             _Symbol,
             direction,
             (accepted ? 1 : 0),
             (long)dealTicket,
             positionId,
             DoubleToString(volume, 2),
             DoubleToString(price, _Digits),
             DoubleToString(sl, _Digits),
             DoubleToString(tp, _Digits),
             DoubleToString(rr, 2),
             DoubleToString(ma, _Digits),
             DoubleToString(rsi, 4),
             DoubleToString(atr, _Digits),
             DoubleToString(bbUpper, _Digits),
             DoubleToString(bbLower, _Digits),
             DoubleToString(distMA, 8),
             DoubleToString(distBB, 8),
             DoubleToString(mlProb, 6),
             DoubleToString(profit, 2),
             reason);

   FileClose(h);
}

bool GetIndicatorState(
   double &ma,
   double &rsi,
   double &atr,
   double &bbUpper,
   double &bbLower,
   double &close1,
   double &high1,
   double &low1
)
{
   double maBuf[3], rsiBuf[3], atrBuf[3], upperBuf[3], lowerBuf[3];

   ArraySetAsSeries(maBuf, true);
   ArraySetAsSeries(rsiBuf, true);
   ArraySetAsSeries(atrBuf, true);
   ArraySetAsSeries(upperBuf, true);
   ArraySetAsSeries(lowerBuf, true);

   if(CopyBuffer(hMA, 0, 0, 3, maBuf) < 3)
      return false;
   if(CopyBuffer(hRSI, 0, 0, 3, rsiBuf) < 3)
      return false;
   if(CopyBuffer(hATR, 0, 0, 3, atrBuf) < 3)
      return false;
   if(CopyBuffer(hBands, 1, 0, 3, upperBuf) < 3)
      return false; // upper band
   if(CopyBuffer(hBands, 2, 0, 3, lowerBuf) < 3)
      return false; // lower band

   ma      = maBuf[1];
   rsi     = rsiBuf[1];
   atr     = atrBuf[1];
   bbUpper = upperBuf[1];
   bbLower = lowerBuf[1];

   close1  = iClose(_Symbol, PERIOD_M15, 1);
   high1   = iHigh(_Symbol, PERIOD_M15, 1);
   low1    = iLow(_Symbol, PERIOD_M15, 1);

   if(close1 == 0.0 || high1 == 0.0 || low1 == 0.0 || atr <= 0.0)
      return false;

   return true;
}

double CalculateVolumeByRisk(const ENUM_ORDER_TYPE type, const double entryPrice, const double slPrice)
{
   double balance            = AccountInfoDouble(ACCOUNT_BALANCE);
   double riskMoneyTotal     = balance * (InpMaxTotalRiskPct / 100.0);
   double riskMoneyPerTrade  = riskMoneyTotal / MathMax(1, InpMaxOpenPositions);

   double profitAtSL = 0.0;
   if(!OrderCalcProfit(type, _Symbol, 1.0, entryPrice, slPrice, profitAtSL))
      return 0.0;

   double lossPerLot = MathAbs(profitAtSL);
   if(lossPerLot <= 0.0)
      return 0.0;

   double rawVolume = riskMoneyPerTrade / lossPerLot;
   return NormalizeVolumeToStep(rawVolume);
}

double ComputeMLProbability(const double rsi, const double atr, const double distMA, const double distBB)
{
   double zrsi    = ZScore(rsi,    InpMeanRSI,    InpStdRSI);
   double zatr    = ZScore(atr,    InpMeanATR,    InpStdATR);
   double zdistMA = ZScore(distMA, InpMeanDistMA, InpStdDistMA);
   double zdistBB = ZScore(distBB, InpMeanDistBB, InpStdDistBB);

   double score =
      InpLR_B0 +
      InpLR_B1_RSI    * zrsi +
      InpLR_B2_ATR    * zatr +
      InpLR_B3_DistMA * zdistMA +
      InpLR_B4_DistBB * zdistBB;

   return Sigmoid(score);
}

void CloseExpiredPositions()
{
   int secondsLimit = PeriodSeconds(PERIOD_M15) * InpMaxHoldingBars;
   datetime nowTime = TimeCurrent();

   for(int i = PositionsTotal() - 1; i >= 0; --i)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0)
         continue;

      if(!PositionSelectByTicket(ticket))
         continue;

      if(PositionGetString(POSITION_SYMBOL) != _Symbol)
         continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagic)
         continue;

      datetime openTime = (datetime)PositionGetInteger(POSITION_TIME);
      if((nowTime - openTime) >= secondsLimit)
      {
         if(!trade.PositionClose(ticket))
         {
            Print("PositionClose failed. Ticket=", ticket,
                  " Retcode=", trade.ResultRetcode(),
                  " Desc=", trade.ResultRetcodeDescription());
         }
      }
   }
}

void TryOpenTrade(
   const ENUM_ORDER_TYPE type,
   const double ma,
   const double rsi,
   const double atr,
   const double bbUpper,
   const double bbLower
)
{
   double entry = (type == ORDER_TYPE_BUY)
                  ? SymbolInfoDouble(_Symbol, SYMBOL_ASK)
                  : SymbolInfoDouble(_Symbol, SYMBOL_BID);

   if(entry <= 0.0 || atr <= 0.0)
      return;

   double stopLevelMin = (double)SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * _Point;
   double slDistance   = MathMax(atr * InpATRMultiplierSL, stopLevelMin);

   if(slDistance <= 0.0)
      return;

   double sl = 0.0, tp = 0.0;
   double distMA = 0.0, distBB = 0.0;
   double rr = RRValue();

   if(type == ORDER_TYPE_BUY)
   {
      sl     = NormalizePrice(entry - slDistance);
      tp     = NormalizePrice(entry + slDistance * rr);
      distMA = (entry - ma) / entry;
      distBB = (entry - bbLower) / entry;
   }
   else
   {
      sl     = NormalizePrice(entry + slDistance);
      tp     = NormalizePrice(entry - slDistance * rr);
      distMA = (ma - entry) / entry;
      distBB = (bbUpper - entry) / entry;
   }

   double mlProb = 1.0;
   bool accepted = true;

   if(InpUseMLFilter)
   {
      mlProb = ComputeMLProbability(rsi, atr, distMA, distBB);
      accepted = (mlProb >= InpMLThreshold);
   }

   AppendCSV(
      "CANDIDATE",
      TimeCurrent(),
      DirectionToString(type),
      accepted,
      0,
      0,
      0.0,
      entry,
      sl,
      tp,
      rr,
      ma,
      rsi,
      atr,
      bbUpper,
      bbLower,
      distMA,
      distBB,
      mlProb,
      0.0,
      "candidate_trade"
   );

   if(!accepted)
      return;

   double volume = CalculateVolumeByRisk(type, entry, sl);
   if(volume <= 0.0)
   {
      AppendCSV(
         "ORDER_FAIL",
         TimeCurrent(),
         DirectionToString(type),
         false,
         0,
         0,
         0.0,
         entry,
         sl,
         tp,
         rr,
         ma,
         rsi,
         atr,
         bbUpper,
         bbLower,
         distMA,
         distBB,
         mlProb,
         0.0,
         "volume_zero"
      );
      return;
   }

   bool requestOk = false;
   string comment = InpUseMLFilter ? "ML_FILTERED" : "BASELINE";

   if(type == ORDER_TYPE_BUY)
      requestOk = trade.Buy(volume, _Symbol, 0.0, sl, tp, comment);
   else
      requestOk = trade.Sell(volume, _Symbol, 0.0, sl, tp, comment);

   uint  retcode     = trade.ResultRetcode();
   ulong dealTicket  = trade.ResultDeal();
   ulong orderTicket = trade.ResultOrder();

   bool executed =
      requestOk &&
      (dealTicket > 0) &&
      (retcode == TRADE_RETCODE_DONE || retcode == TRADE_RETCODE_DONE_PARTIAL);

   if(!executed)
   {
      string failReason =
         "requestOk=" + IntegerToString((int)requestOk) +
         " retcode=" + IntegerToString((int)retcode) +
         " desc=" + trade.ResultRetcodeDescription() +
         " order=" + IntegerToString((int)orderTicket) +
         " deal=" + IntegerToString((int)dealTicket);

      AppendCSV(
         "ORDER_FAIL",
         TimeCurrent(),
         DirectionToString(type),
         false,
         dealTicket,
         0,
         volume,
         entry,
         sl,
         tp,
         rr,
         ma,
         rsi,
         atr,
         bbUpper,
         bbLower,
         distMA,
         distBB,
         mlProb,
         0.0,
         failReason
      );

      Print("Trade failed: ", failReason);
      return;
   }

   long positionId = 0;
   if(HistoryDealSelect(dealTicket))
      positionId = (long)HistoryDealGetInteger(dealTicket, DEAL_POSITION_ID);

   AppendCSV(
      "ENTRY",
      TimeCurrent(),
      DirectionToString(type),
      true,
      dealTicket,
      positionId,
      volume,
      entry,
      sl,
      tp,
      rr,
      ma,
      rsi,
      atr,
      bbUpper,
      bbLower,
      distMA,
      distBB,
      mlProb,
      0.0,
      comment
   );
}

void EvaluateSignals()
{
   if(CountOpenPositionsByMagic() >= InpMaxOpenPositions)
      return;

   double ma, rsi, atr, bbUpper, bbLower, close1, high1, low1;
   if(!GetIndicatorState(ma, rsi, atr, bbUpper, bbLower, close1, high1, low1))
      return;

   bool longSignal  = InpAllowLong  && (close1 > ma) && (low1 <= bbLower);
   bool shortSignal = InpAllowShort && (close1 < ma) && (high1 >= bbUpper);

   // Tillåt båda riktningar oberoende av varandra samma bar
   if(longSignal)
      TryOpenTrade(ORDER_TYPE_BUY,  ma, rsi, atr, bbUpper, bbLower);
   if(shortSignal)
      TryOpenTrade(ORDER_TYPE_SELL, ma, rsi, atr, bbUpper, bbLower);
}

int OnInit()
{
   if(_Symbol != REQUIRED_SYMBOL)
   {
      Print("Attach this EA to ", REQUIRED_SYMBOL, " only.");
      return INIT_FAILED;
   }

   if(_Period != PERIOD_M15)
   {
      Print("Attach this EA to M15 only.");
      return INIT_FAILED;
   }

   trade.SetExpertMagicNumber(InpMagic);
   trade.SetDeviationInPoints(InpSlippagePoints);

   EnsureCSVHeader();

   hMA    = iMA(_Symbol, PERIOD_M15, InpMAPeriod, 0, MODE_SMA, PRICE_CLOSE);
   hRSI   = iRSI(_Symbol, PERIOD_M15, InpRSIPeriod, PRICE_CLOSE);
   hATR   = iATR(_Symbol, PERIOD_M15, InpATRPeriod);
   hBands = iBands(_Symbol, PERIOD_M15, InpBBPeriod, 0, InpBBDeviation, PRICE_CLOSE);

   if(hMA == INVALID_HANDLE ||
      hRSI == INVALID_HANDLE ||
      hATR == INVALID_HANDLE ||
      hBands == INVALID_HANDLE)
   {
      Print("Failed to create one or more indicator handles.");
      return INIT_FAILED;
   }

   return INIT_SUCCEEDED;
}

void OnDeinit(const int reason)
{
   if(hMA != INVALID_HANDLE)
      IndicatorRelease(hMA);
   if(hRSI != INVALID_HANDLE)
      IndicatorRelease(hRSI);
   if(hATR != INVALID_HANDLE)
      IndicatorRelease(hATR);
   if(hBands != INVALID_HANDLE)
      IndicatorRelease(hBands);
}

void OnTick()
{
   CloseExpiredPositions();

   if(!IsNewBar())
      return;

   EvaluateSignals();
}

void OnTradeTransaction(
   const MqlTradeTransaction &trans,
   const MqlTradeRequest &request,
   const MqlTradeResult &result
)
{
   if(!InpLogToCSV)
      return;

   if(trans.type != TRADE_TRANSACTION_DEAL_ADD)
      return;

   ulong dealTicket = trans.deal;
   if(dealTicket == 0)
      return;

   if(!HistoryDealSelect(dealTicket))
      return;

   string symbol = HistoryDealGetString(dealTicket, DEAL_SYMBOL);
   long magic    = HistoryDealGetInteger(dealTicket, DEAL_MAGIC);
   long entry    = HistoryDealGetInteger(dealTicket, DEAL_ENTRY);

   if(symbol != _Symbol || magic != InpMagic)
      return;

   if(entry != DEAL_ENTRY_OUT && entry != DEAL_ENTRY_OUT_BY)
      return;

   datetime dealTime = (datetime)HistoryDealGetInteger(dealTicket, DEAL_TIME);
   long dealType     = HistoryDealGetInteger(dealTicket, DEAL_TYPE);
   long positionId   = HistoryDealGetInteger(dealTicket, DEAL_POSITION_ID);
   double volume     = HistoryDealGetDouble(dealTicket, DEAL_VOLUME);
   double price      = HistoryDealGetDouble(dealTicket, DEAL_PRICE);
   double profit     = HistoryDealGetDouble(dealTicket, DEAL_PROFIT);

   AppendCSV(
      "EXIT",
      dealTime,
      DealTypeToString(dealType),
      true,
      dealTicket,
      positionId,
      volume,
      price,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      profit,
      "deal_exit"
   );
}