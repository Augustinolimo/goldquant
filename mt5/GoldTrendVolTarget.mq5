//+------------------------------------------------------------------+
//| GoldTrendVolTarget - same rule as goldquant "trend_voltarget".   |
//| Long gold or flat. Runs only in the Strategy Tester or on DEMO.  |
//| Research tool: it has NOT been shown to beat holding gold.       |
//| Attach to a gold chart (XAUUSD). It always reads DAILY bars.     |
//+------------------------------------------------------------------+
#property strict
#property version "1.00"
#include <Trade/Trade.mqh>

input double InpAllocation = 0.10;   // Share of equity used at 100% signal (max 0.50)
input double InpTargetVol  = 0.12;   // Target yearly volatility
input double InpMinTrade   = 0.02;   // Ignore changes below this share of equity
input long   InpMagic      = 20261230;

CTrade   trade;
datetime doneBar = 0;
datetime lastTry = 0;

bool Allowed()
  {
   return MQLInfoInteger(MQL_TESTER) ||
          AccountInfoInteger(ACCOUNT_TRADE_MODE) == ACCOUNT_TRADE_MODE_DEMO;
  }

int OnInit()
  {
   if(!Allowed())
     {
      Print("Refused: this advisor runs on DEMO accounts only.");
      return INIT_FAILED;
     }
   if(InpAllocation <= 0 || InpAllocation > 0.50 || InpTargetVol <= 0)
      return INIT_PARAMETERS_INCORRECT;
   trade.SetExpertMagicNumber(InpMagic);
   trade.SetTypeFillingBySymbol(_Symbol);
   return INIT_SUCCEEDED;
  }

// Signal 0..1 from completed daily bars only. Returns false if history is short.
bool Signal(double &weight)
  {
   double c[];
   ArraySetAsSeries(c, true);
   if(CopyClose(_Symbol, PERIOD_D1, 1, 253, c) < 253)
      return false;
   double sma = 0;
   for(int i = 0; i < 200; i++)
      sma += c[i];
   sma /= 200;
   double trend = ((c[0] > sma ? 1.0 : 0.0) + (c[0] > c[252] ? 1.0 : 0.0)) / 2.0;
   double mean = 0, var = 0, r[60];
   for(int i = 0; i < 60; i++)
     {
      r[i] = MathLog(c[i] / c[i + 1]);
      mean += r[i];
     }
   mean /= 60;
   for(int i = 0; i < 60; i++)
      var += (r[i] - mean) * (r[i] - mean);
   double vol = MathSqrt(var / 59) * MathSqrt(252.0);
   weight = trend * (vol > 0 ? MathMin(1.0, InpTargetVol / vol) : 1.0);
   return true;
  }

// Lots this advisor currently holds (buys only).
double Held()
  {
   double lots = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0 || PositionGetString(POSITION_SYMBOL) != _Symbol ||
         PositionGetInteger(POSITION_MAGIC) != InpMagic ||
         PositionGetInteger(POSITION_TYPE) != POSITION_TYPE_BUY)
         continue;
      lots += PositionGetDouble(POSITION_VOLUME);
     }
   return lots;
  }

// Close up to "lots" of our own buys. Never opens a short.
bool Reduce(double lots)
  {
   bool hedging = AccountInfoInteger(ACCOUNT_MARGIN_MODE) == ACCOUNT_MARGIN_MODE_RETAIL_HEDGING;
   for(int i = PositionsTotal() - 1; i >= 0 && lots > 1e-8; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0 || PositionGetString(POSITION_SYMBOL) != _Symbol ||
         PositionGetInteger(POSITION_MAGIC) != InpMagic ||
         PositionGetInteger(POSITION_TYPE) != POSITION_TYPE_BUY)
         continue;
      double vol = PositionGetDouble(POSITION_VOLUME);
      double cut = MathMin(vol, lots);
      bool sent;
      if(cut >= vol - 1e-8)
         sent = trade.PositionClose(ticket);
      else
         sent = hedging ? trade.PositionClosePartial(ticket, cut) : trade.Sell(cut, _Symbol);
      if(!sent || trade.ResultRetcode() != TRADE_RETCODE_DONE)
         return false;
      lots -= cut;
     }
   return true;
  }

void OnTick()
  {
   datetime bar = iTime(_Symbol, PERIOD_D1, 0);
   if(bar == 0 || bar == doneBar || !Allowed() || TimeCurrent() - lastTry < 60)
      return;
   lastTry = TimeCurrent();

   double weight;
   if(!Signal(weight))
      return;                       // not enough daily history yet

   double price    = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double contract = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_CONTRACT_SIZE);
   double step     = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double minLot   = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double equity   = AccountInfoDouble(ACCOUNT_EQUITY);
   if(price <= 0 || contract <= 0 || step <= 0)
      return;

   // Assumes the account currency is the gold quote currency (USD).
   double wanted = weight * InpAllocation * equity / (price * contract);
   double target = NormalizeDouble(MathFloor(wanted / step + 1e-8) * step, 8);
   if(target < minLot)
     {
      if(weight > 0)
         PrintFormat("Signal %.0f%% but size %.4f is below the minimum lot %.2f. "
                     "Use a larger demo balance.", weight * 100, wanted, minLot);
      target = 0;
     }

   double held   = Held();
   double change = NormalizeDouble(target - held, 8);
   bool small = target > 0 && MathAbs(change) * contract * price < InpMinTrade * equity;
   if(MathAbs(change) < step / 2 || small)
     {
      doneBar = bar;
      return;
     }

   bool ok;
   if(change > 0)
      ok = trade.Buy(change, _Symbol) && trade.ResultRetcode() == TRADE_RETCODE_DONE;
   else
      ok = Reduce(-change);
   PrintFormat("Signal %.0f%%  held %.2f  target %.2f  %s",
               weight * 100, held, target, ok ? "done" : "failed, will retry");
   if(ok)
      doneBar = bar;                // otherwise try again (market may be closed)
  }
//+------------------------------------------------------------------+
