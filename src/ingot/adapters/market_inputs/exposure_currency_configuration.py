"""Source-bound currency configuration inputs for selected Exposure demand.

This records which external registrations intersect the actual selected market
currency tokens. It deliberately does not claim that the registrations are
economically inert: that requires binding the pinned native CurrencyParser.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET


# Pinned ORE bf423b2b registry semantics. Codes and alias order are copied
# from OREData/ored/utilities/currencyparser.cpp reset() and
# OREData/ored/configuration/currencyconfig.cpp addCurrencies().
ORE_CURRENCY_PARSER_SHA256 = "5860bd9e2ca3d49acd03a60e00a8593a33eea4900299e40844cf750998369bc4"
ORE_CURRENCY_CONFIG_SHA256 = "6a55dfef2de8203a8927deb14a743fc9ed9ed23e55963fe97ce867406695f6c9"
ORE_BUILTIN_CURRENCY_CODES = frozenset("""
AED AOA ARS ATS AUD BEF BGN BHD BRL BWP CAD CHF CLF CLP CNH CNY COP COU CZK DEM DKK EGP ESP ETB EUR FIM FRF GBP GEL GHS GRD HKD HRK HUF IDR IEP ILS INR ISK ITL JOD JPY KES KRW KWD KZT LKR LUF MAD MUR MXN MXV MYR NGN NLG NOK NZD OMR PEN PHP PKR PLN PTE QAR RON RSD RUB SAR SEK SGD THB TND TRY TWD UAH UGX USD UYU VND XOF ZAR ZMW
""".split())
ORE_BUILTIN_METAL_CODES = frozenset({"XAG", "XAU", "XPT", "XPD"})
ORE_BUILTIN_CRYPTO_CODES = frozenset({"XBT", "BTC", "ETH", "ETC", "BCH", "XRP", "LTC"})
ORE_BUILTIN_MINOR_CURRENCIES = {
    "EUc": "EUR", "GBp": "GBP", "GBX": "GBP", "ILa": "ILS", "ILX": "ILS",
    "ILs": "ILS", "KWf": "KWD", "ILA": "ILS", "ZAc": "ZAR", "ZAC": "ZAR",
    "ZAX": "ZAR", "USc": "USD",
}


@dataclass(frozen=True, slots=True)
class CurrencyRegistrationSource:
    code: str
    name: str
    currency_type: str
    minor_unit_codes_raw: str
    source_path: str
    minor_unit_codes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CurrencyConfigurationSourceEvidence:
    source_path: str
    source_sha256: str
    selected_tokens: tuple[str, ...]
    matching_registrations: tuple[CurrencyRegistrationSource, ...]
    all_registrations: tuple[CurrencyRegistrationSource, ...] = ()
    selected_token_resolutions: tuple[tuple[str, str], ...] = ()
    unconsumed_registration_codes: tuple[str, ...] = ()
    registry_semantics: str = ""

    def __post_init__(self) -> None:
        if (len(self.source_sha256) != 64
                or tuple(sorted(set(self.selected_tokens))) != self.selected_tokens
                or any(len(token) != 3 or not token.isascii() or not token.isalpha()
                       for token in self.selected_tokens)
                or tuple(token for token, _ in self.selected_token_resolutions)
                != self.selected_tokens
                or any(len(code) != 3 or not code.isascii() or not code.isalpha()
                       for _, code in self.selected_token_resolutions)
                or self.registry_semantics != "PINNED_ORE_SELECTED_CURRENCY_MAPPINGS_UNCHANGED"):
            raise ValueError("currency configuration source evidence is incomplete")

    def as_dict(self) -> dict:
        return {
            "status": self.registry_semantics,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "selected_tokens": self.selected_tokens,
            "matching_registrations": [
                {
                    "code": item.code,
                    "name": item.name,
                    "currency_type": item.currency_type,
                    "minor_unit_codes_raw": item.minor_unit_codes_raw,
                    "source_path": item.source_path,
                }
                for item in self.matching_registrations
            ],
            "selected_token_resolutions": [
                {"token": token, "currency_code": code}
                for token, code in self.selected_token_resolutions
            ],
            "unconsumed_registration_codes": self.unconsumed_registration_codes,
            "ore_currency_parser_sha256": ORE_CURRENCY_PARSER_SHA256,
            "ore_currency_config_sha256": ORE_CURRENCY_CONFIG_SHA256,
        }

    def assert_unchanged(self) -> None:
        if sha256(Path(self.source_path).read_bytes()).hexdigest() != self.source_sha256:
            raise ValueError("currency configuration changed after source evidence was captured")


def selected_currency_configuration_source(
    path: Path, selected_tokens: set[str] | frozenset[str],
) -> CurrencyConfigurationSourceEvidence:
    """Bind configured entries whose codes match actual selected market tokens."""
    source = Path(path).resolve()
    raw = source.read_bytes()
    root = ET.fromstring(raw)
    if root.tag != "CurrencyConfig":
        raise ValueError("currency configuration root must be CurrencyConfig")
    selected = tuple(sorted({token.strip() for token in selected_tokens}))
    if any(len(token) != 3 or not token.isascii() or not token.isalpha() for token in selected):
        raise ValueError("selected currency tokens must be three ASCII letters")
    configured: dict[str, CurrencyRegistrationSource] = {}
    for node in root.findall("./Currency"):
        code = (node.findtext("ISOCode") or "").strip()
        name = (node.findtext("Name") or "").strip()
        currency_type = (node.findtext("CurrencyType") or "Major").strip()
        if (len(code) != 3 or not code.isascii() or not code.isalpha()
                or not name or currency_type not in {
                    "Major", "Fiat Currency", "Fiat", "Metal", "Precious Metal",
                    "Crypto", "Cryptocurrency",
                } or code in configured):
            raise ValueError("currency configuration has invalid or duplicate registrations")
        minor = (node.findtext("MinorUnitCodes") or "").strip()
        minor_codes = tuple(part.strip() for part in minor.split(",") if part.strip())
        _validate_native_registration(node, currency_type, minor_codes)
        configured[code] = CurrencyRegistrationSource(
            code=code, name=name, currency_type=currency_type,
            minor_unit_codes_raw=minor,
            source_path=f"CurrencyConfig/Currency[ISOCode='{code}']",
            minor_unit_codes=minor_codes,
        )
    resolutions, unconsumed = replay_selected_currency_registry(
        selected, tuple(configured.values()))
    return CurrencyConfigurationSourceEvidence(
        source_path=str(source), source_sha256=sha256(raw).hexdigest(),
        selected_tokens=selected,
        matching_registrations=tuple(configured[token] for token in selected if token in configured),
        all_registrations=tuple(configured.values()),
        selected_token_resolutions=resolutions,
        unconsumed_registration_codes=unconsumed,
        registry_semantics="PINNED_ORE_SELECTED_CURRENCY_MAPPINGS_UNCHANGED",
    )


def _validate_native_registration(node: ET.Element, currency_type: str,
                                 minor_codes: tuple[str, ...]) -> None:
    """Reject parse cases for which this bounded ORE replay cannot prove semantics."""
    if currency_type not in {"Major", "Fiat Currency", "Fiat", "Metal", "Precious Metal",
                             "Crypto", "Cryptocurrency"}:
        raise ValueError(f"unsupported native currency type {currency_type!r}")
    if any(not code or len(code) != 3 or not code.isascii() or not code.isalpha()
           for code in minor_codes):
        raise ValueError("currency configuration has an invalid minor-unit code")
    numeric = (node.findtext("NumericCode") or "999").strip()
    fractions = (node.findtext("FractionsPerUnit") or "").strip()
    precision = (node.findtext("RoundingPrecision") or "").strip()
    rounding = (node.findtext("RoundingType") or "").strip()
    if (not numeric.isdecimal() or not fractions.isdecimal() or int(fractions) <= 0
            or not precision.isdecimal() or rounding not in {"None", "Up", "Down", "Closest"}):
        raise ValueError("currency configuration contains fields outside verified native parsing")


def replay_selected_currency_registry(
    selected_tokens: tuple[str, ...] | list[str] | set[str],
    registrations: tuple[CurrencyRegistrationSource, ...] | list[CurrencyRegistrationSource],
) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    """Replay pinned ORE addCurrency ordering and reject any consumed mapping change.

    The replay is request-local: it has no QuantLib or process-global registry
    mutations. It only accepts tokens that resolve in ORE's pinned base parser.
    """
    selected = tuple(sorted(set(selected_tokens)))
    for token in selected:
        if not isinstance(token, str) or len(token) != 3 or not token.isascii() or not token.isalpha():
            raise ValueError("selected currency tokens must be exact three-letter parser tokens")
    majors = set(ORE_BUILTIN_CURRENCY_CODES)
    metals = set(ORE_BUILTIN_METAL_CODES)
    crypto = set(ORE_BUILTIN_CRYPTO_CODES)
    minor = dict(ORE_BUILTIN_MINOR_CURRENCIES)

    def lookup(token: str) -> str | None:
        if token in majors or token in metals or token in crypto:
            return token
        return minor.get(token)

    before = {token: lookup(token) for token in selected}
    unresolved = sorted(token for token, code in before.items() if code is None)
    if unresolved:
        raise ValueError(f"selected currency tokens are not verified in pinned ORE baseline: {unresolved}")
    seen_config_codes: set[str] = set()
    consumed_registrations: set[str] = set()
    for registration in registrations:
        code = registration.code
        if code in majors or code in metals or code in crypto or code in seen_config_codes:
            # Native addCurrency/addMetal/addCrypto return before changing aliases.
            continue
        seen_config_codes.add(code)
        if registration.currency_type in {"Metal", "Precious Metal"}:
            metals.add(code)
        elif registration.currency_type in {"Crypto", "Cryptocurrency"}:
            crypto.add(code)
        else:
            majors.add(code)
            for alias in registration.minor_unit_codes:
                minor[alias] = code
        affected = {token: lookup(token) for token in selected}
        changed = sorted(token for token, previous in before.items()
                         if affected[token] != previous)
        if changed:
            consumed_registrations.add(code)
            raise ValueError(
                f"currency configuration changes selected ORE currency lookup(s) {changed} "
                f"when registering {code!r}")
    resolutions = tuple((token, before[token] or "") for token in selected)
    unconsumed = tuple(sorted(registration.code for registration in registrations
                              if registration.code not in consumed_registrations))
    return resolutions, unconsumed
