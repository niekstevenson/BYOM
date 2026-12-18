#pragma once
#include <Rcpp.h>
#include "mapping.hpp"

namespace byom {

// Keep the R parser out of the numerical headers. The caller assigns input slots.
template<class Index>
Expression read_expression(SEXP formula, const Index& index) {
    using Node = Expression::Node;
    static const std::vector<std::string> operators{
        "", "", "+", "-", "*", "/", "^", "exp", "log", "sqrt", "abs",
        "pnorm", "plogis", "tanh", "log1p", "expm1", "is.na", "is.finite",
        "!", "min", "max", "==", "!=", "<", "<=", ">", ">=", "&", "|", "ifelse"};
    Expression result;
    auto& nodes = result.nodes;
    std::function<int(SEXP)> parse = [&](SEXP x) -> int {
        Node node{};
        if (Rf_isSymbol(x)) {
            node.left = index(CHAR(PRINTNAME(x)));
        } else if ((Rf_isNumeric(x) || Rf_isLogical(x)) && Rf_length(x) == 1) {
            node.op = Node::Constant;
            node.value = Rcpp::as<double>(x);
        } else {
            if (!Rf_isLanguage(x) || !Rf_isSymbol(CAR(x))) Rcpp::stop("Invalid scalar expression");
            std::string op = CHAR(PRINTNAME(CAR(x)));
            if (op == "(") return parse(CADR(x));
            auto it = std::find(operators.begin() + 2, operators.end(), op);
            if (it == operators.end()) Rcpp::stop("Unsupported operation: " + op);
            node.op = Node::Op(it - operators.begin());
            if ((op == "-" || op == "+") && Rf_length(x) == 2) {
                node.left = nodes.size();
                nodes.push_back({Node::Constant});
                node.right = parse(CADR(x));
            } else {
                int arity = node.op == Node::If ? 3 : (node.op <= Node::Power || node.op >= Node::Min ? 2 : 1);
                if (Rf_length(x) != arity + 1) Rcpp::stop("Wrong number of arguments to " + op);
                node.left = parse(CADR(x));
                if (arity >= 2) node.right = parse(CADDR(x));
                if (arity == 3) node.other = parse(CADDDR(x));
            }
        }
        nodes.push_back(node);
        return nodes.size() - 1;
    };
    parse(formula);
    return result;
}
} // namespace byom
