"""Typed PBRT loading failures, including unsupported authored features."""


__enum PbrtErrorKind(Equatable, ImplicitlyCopyable, Writable):
    case invalid_input
    case unsupported_feature


@fieldwise_init
struct PbrtSource(Copyable):
    """Source location supplied by the parser when an error is created."""

    var path: String
    var line: Int
    var directive: String

    def invalid_input(self, message: Some[Writable]) -> PbrtError:
        return PbrtError(
            .invalid_input,
            String(message),
            self.path,
            self.line,
            self.directive,
            "",
        )

    def unsupported(
        self, message: Some[Writable], parameter: String = ""
    ) -> PbrtError:
        return PbrtError(
            .unsupported_feature,
            String(message),
            self.path,
            self.line,
            self.directive,
            parameter,
        )


@fieldwise_init
struct PbrtError(Copyable, Writable):
    """A catchable load error with structured category and source context.

    All PBRT entrypoints raise this type. Unsupported declarations use
    `unsupported_feature`; malformed input and asset failures use
    `invalid_input`. Included-file errors retain their original location.
    """

    var kind: PbrtErrorKind
    var message: String
    var path: String
    var line: Int
    var directive: String
    var parameter: String

    @staticmethod
    def invalid_input(message: Some[Writable], *, source: PbrtSource) -> Self:
        return source.invalid_input(message)

    @staticmethod
    def unsupported(
        message: Some[Writable], parameter: String = "", *, source: PbrtSource
    ) -> Self:
        return source.unsupported(message, parameter)

    def write_to(self, mut writer: Some[Writer]):
        if self.directive:
            writer.write(
                self.path if self.path else String("<memory>"),
                ":",
                self.line,
                ": ",
                self.directive,
                ": ",
            )
        writer.write(self.message)
