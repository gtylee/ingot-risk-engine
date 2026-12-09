#include <qle/termstructures/discountratiomodifiedcurve.hpp>
#include <ql/termstructures/yield/discountcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/calendars/target.hpp>
#include <iomanip>
#include <iostream>
using namespace QuantLib;
using namespace QuantExt;
int main() {
    Date asof(2,January,2024), finalDate(2,January,2029);
    auto a = ext::make_shared<FlatForward>(asof, .03, Actual365Fixed());
    auto b = ext::make_shared<FlatForward>(asof, .05, Actual360());
    auto c = ext::make_shared<FlatForward>(asof, .04, Actual365Fixed());
    for (auto curve : {a,b,c}) curve->enableExtrapolation();
    DiscountRatioModifiedCurve flat{Handle<YieldTermStructure>(a),Handle<YieldTermStructure>(b),Handle<YieldTermStructure>(c)};
    std::cout << std::setprecision(17) << "flat," << flat.discount(finalDate) << "\n";
    auto d = ext::make_shared<DiscountCurve>(std::vector<Date>{asof, asof+365, asof+880, asof+1642},
                                             std::vector<DiscountFactor>{1.,.975,.924,.842},Actual365Fixed(),TARGET());
    auto n = ext::make_shared<DiscountCurve>(std::vector<Date>{asof+3, asof+367, asof+711, asof+1500},
                                             std::vector<DiscountFactor>{1.,.960,.930,.809},Actual360());
    auto q = ext::make_shared<DiscountCurve>(std::vector<Date>{asof-2,asof+475,asof+928,asof+1820},
                                             std::vector<DiscountFactor>{1.,.965,.920,.784},Actual365Fixed());
    for(auto curve : {d,n,q}) curve->enableExtrapolation();
    DiscountRatioModifiedCurve ratio{Handle<YieldTermStructure>(d),Handle<YieldTermStructure>(n),Handle<YieldTermStructure>(q)};
    for(int i=0;i<=3000;i+=7) std::cout << i << "," << ratio.discount(asof+i) << "\n";
    for(double t: {0.,.031,364./360.,708./360.,1497./360.,6.234567})
      std::cout << "t" << t << "," << ratio.discount(t) << "\n";
}
