#include <ql/settings.hpp>
#include <ql/termstructures/yield/piecewiseyieldcurve.hpp>
#include <ql/termstructures/yield/ratehelpers.hpp>
#include <ql/termstructures/yield/discountcurve.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/bmaindex.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <iomanip>
#include <iostream>
using namespace QuantLib;
int main() {
    Date asof(5,February,2016);
    Settings::instance().evaluationDate()=asof;
    IborCoupon::Settings::instance().createAtParCoupons();
    auto d=ext::make_shared<DiscountCurve>(std::vector<Date>{asof,asof+340,asof+880,asof+1826},
                                             std::vector<DiscountFactor>{1.,.993,.951,.902},Actual365Fixed());
    auto p=ext::make_shared<DiscountCurve>(std::vector<Date>{asof,asof+364,asof+715,asof+1826},
                                             std::vector<DiscountFactor>{1.,.977,.931,.815},Actual360());
    d->enableExtrapolation();
    p->enableExtrapolation();
    auto bma=ext::make_shared<BMAIndex>();
    for(int k=1;k<=40;++k) if(bma->isValidFixingDate(asof-k)) bma->addFixing(asof-k,.021,true);
    for (int bmaSettlement : {4,1}) for (bool overnight : {false,true}) {
        ext::shared_ptr<IborIndex> index= overnight ?
            ext::static_pointer_cast<IborIndex>(ext::make_shared<Sofr>(Handle<YieldTermStructure>(p))) :
            ext::make_shared<USDLibor>(Period(3,Months),Handle<YieldTermStructure>(p));
        std::vector<ext::shared_ptr<RateHelper>> helpers;
        for (int i=0;i<3;++i) {
            auto q=ext::make_shared<SimpleQuote>(.7+.05*i);
            helpers.push_back(ext::make_shared<BMASwapRateHelper>(
                Handle<Quote>(q),Period(i+1,Years),
                bmaSettlement,bma->fixingCalendar(),Period(3,Months),ModifiedFollowing,bma->dayCounter(),bma,
                TARGET(),Following,3,
                5, Period(6,Months),index->businessDayConvention(),index,
                UnitedStates(UnitedStates::Settlement),Following,2,
                overnight ? 2 : 0,Handle<YieldTermStructure>(d),Pillar::LastRelevantDate));
        }
        PiecewiseYieldCurve<Discount,LogLinear> curve(asof,helpers,Actual365Fixed());
        curve.enableExtrapolation();
        auto dates=curve.dates();
        auto values=curve.data();
        for(size_t i=0;i<dates.size();++i) {
            std::cout<<bmaSettlement<<","<<(overnight?"ON":"IBOR")<<","<<dates[i].serialNumber()<<","<<std::setprecision(17)<<values[i]<<"\n";
        }
        for (size_t i=0;i<helpers.size();++i) {
          auto helper=ext::dynamic_pointer_cast<BMASwapRateHelper>(helpers[i]);
          auto sw=helper->swap();
          sw->deepUpdate();
          for(auto item : {std::make_pair("bma",sw->bmaLeg()),std::make_pair("index",sw->indexLeg())})
            for(auto cf : item.second) {
              auto c=ext::dynamic_pointer_cast<Coupon>(cf);
              std::cerr<<bmaSettlement<<","<<(overnight?"ON":"IBOR")<<","<<i<<","<<item.first<<","<<c->accrualStartDate().serialNumber()<<","<<c->accrualEndDate().serialNumber()<<","<<c->date().serialNumber()<<","<<std::setprecision(17)<<c->amount()/100. / (std::string(item.first)=="index" ? (.7+.05*i) : 1.)<<"\n";
            }
        }
    }
}
