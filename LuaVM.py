import struct
import sys
import re
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional, Union
from dataclasses import dataclass, field
from enum import IntEnum, auto

LUA_SIGNATURE = b"\x1bLua"
LUA_VERSION = 0x51
LUA_FORMAT = 0x00

class Op(IntEnum):
    MOVE = 0       # R(A) := R(B)
    LOADK = 1      # R(A) := Kst(Bx)
    LOADBOOL = 2   # R(A) := (Bool)B; if (C) pc++
    LOADNIL = 3    # R(A) := ... := R(B) := nil
    GETUPVAL = 4   # R(A) := UpValue[B]
    GETGLOBAL = 5  # R(A) := Gbl[Kst(Bx)]
    GETTABLE = 6   # R(A) := R(B)[RK(C)]
    SETGLOBAL = 7  # Gbl[Kst(Bx)] := R(A)
    SETUPVAL = 8   # UpValue[B] := R(A)
    SETTABLE = 9   # R(A)[RK(B)] := RK(C)
    NEWTABLE = 10  # R(A) := {} (size = B,C)
    SELF = 11      # R(A+1) := R(B); R(A) := R(B)[RK(C)]
    ADD = 12       # R(A) := RK(B) + RK(C)
    SUB = 13       # R(A) := RK(B) - RK(C)
    MUL = 14       # R(A) := RK(B) * RK(C)
    DIV = 15       # R(A) := RK(B) / RK(C)
    MOD = 16       # R(A) := RK(B) % RK(C)
    POW = 17       # R(A) := RK(B) ^ RK(C)
    UNM = 18       # R(A) := -R(B)
    NOT = 19       # R(A) := not R(B)
    LEN = 20       # R(A) := length of R(B)
    CONCAT = 21    # R(A) := R(B).. ... ..R(C)
    JMP = 22       # pc+=sBx
    EQ = 23        # if ((RK(B) == RK(C)) ~= A) then pc++
    LT = 24        # if ((RK(B) <  RK(C)) ~= A) then pc++
    LE = 25        # if ((RK(B) <= RK(C)) ~= A) then pc++
    TEST = 26      # if not (R(A) <=> C) then pc++
    TESTSET = 27   # if (R(B) <=> C) then R(A) := R(B) else pc++
    CALL = 28      # R(A), ... ,R(A+C-2) := R(A)(R(A+1), ... ,R(A+B-1))
    TAILCALL = 29  # return R(A)(R(A+1), ... ,R(A+B-1))
    RETURN = 30    # return R(A), ... ,R(A+B-2)
    FORLOOP = 31   # R(A)+=R(A+2); if R(A) <?= R(A+1) then { pc+=sBx; R(A+3)=R(A) }
    FORPREP = 32   # R(A)-=R(A+2); pc+=sBx
    TFORLOOP = 33  # R(A+3), ... ,R(A+2+C) := R(A)(R(A+1), R(A+2)); if R(A+3) ~= nil then R(A+2)=R(A+3) else pc++
    SETLIST = 34   # R(A)[(C-1)*FPF+i] := R(A+i), 1 <= i <= B
    CLOSE = 35     # close all variables in the stack up to (>=) R(A)
    CLOSURE = 36   # R(A) := closure(KPROTO[Bx], R(A), ... ,R(A+n))
    VARARG = 37    # R(A), R(A+1), ..., R(A+B-1) = vararg

class TokenType(IntEnum):
    EOF = auto()
    NUMBER = auto()
    STRING = auto()
    NAME = auto()
    PLUS = auto()
    MINUS = auto()
    STAR = auto()
    SLASH = auto()
    PERCENT = auto()
    CARET = auto()
    LPAREN = auto()
    RPAREN = auto()
    LBRACE = auto()
    RBRACE = auto()
    LBRACKET = auto()
    RBRACKET = auto()
    COMMA = auto()
    DOT = auto()
    SEMICOLON = auto()
    EQUALS = auto()
    EQUAL_EQUAL = auto()
    NOT_EQUAL = auto()
    LESS = auto()
    LESS_EQUAL = auto()
    GREATER = auto()
    GREATER_EQUAL = auto()
    CONCAT = auto()
    # Keywords
    AND = auto()
    BREAK = auto()
    DO = auto()
    ELSE = auto()
    ELSEIF = auto()
    END = auto()
    FALSE = auto()
    FOR = auto()
    FUNCTION = auto()
    IF = auto()
    IN = auto()
    LOCAL = auto()
    NIL = auto()
    NOT = auto()
    OR = auto()
    REPEAT = auto()
    RETURN = auto()
    THEN = auto()
    TRUE = auto()
    UNTIL = auto()
    WHILE = auto()

KEYWORDS = {
    'and': TokenType.AND, 'break': TokenType.BREAK, 'do': TokenType.DO,
    'else': TokenType.ELSE, 'elseif': TokenType.ELSEIF, 'end': TokenType.END,
    'false': TokenType.FALSE, 'for': TokenType.FOR, 'function': TokenType.FUNCTION,
    'if': TokenType.IF, 'in': TokenType.IN, 'local': TokenType.LOCAL,
    'nil': TokenType.NIL, 'not': TokenType.NOT, 'or': TokenType.OR,
    'repeat': TokenType.REPEAT, 'return': TokenType.RETURN, 'then': TokenType.THEN,
    'true': TokenType.TRUE, 'until': TokenType.UNTIL, 'while': TokenType.WHILE,
}

@dataclass
class Token:
    type: TokenType
    value: Any
    line: int

@dataclass
class ASTNode:
    pass

@dataclass
class NumberNode(ASTNode):
    value: float

@dataclass
class StringNode(ASTNode):
    value: str

@dataclass
class NilNode(ASTNode):
    pass

@dataclass
class BoolNode(ASTNode):
    value: bool

@dataclass
class NameNode(ASTNode):
    name: str

@dataclass
class BinOpNode(ASTNode):
    op: str
    left: ASTNode
    right: ASTNode

@dataclass
class UnaryOpNode(ASTNode):
    op: str
    operand: ASTNode

@dataclass
class CallNode(ASTNode):
    func: ASTNode
    args: List[ASTNode]

@dataclass
class AssignNode(ASTNode):
    targets: List[str]
    values: List[ASTNode]

@dataclass
class LocalNode(ASTNode):
    names: List[str]
    values: List[ASTNode]

@dataclass
class ReturnNode(ASTNode):
    values: List[ASTNode]

@dataclass
class BlockNode(ASTNode):
    statements: List[ASTNode]

@dataclass
class IfNode(ASTNode):
    condition: ASTNode
    then_block: BlockNode
    else_block: Optional[BlockNode]

@dataclass
class WhileNode(ASTNode):
    condition: ASTNode
    block: BlockNode

@dataclass
class ForNode(ASTNode):
    var: str
    start: ASTNode
    end: ASTNode
    step: Optional[ASTNode]
    block: BlockNode

class Lexer:  
    def __init__(self, source: str):
        self.source = source
        self.pos = 0
        self.line = 1
        self.tokens: List[Token] = []
    
    def tokenize(self) -> List[Token]:
        while self.pos < len(self.source):
            self.skip_whitespace()
            
            if self.pos >= len(self.source):
                break
            
            if self.peek() == '-' and self.peek(1) == '-':
                self.skip_comment()
                continue
            
            if self.peek().isdigit():
                self.tokens.append(self.read_number())
            elif self.peek() in '"\'':
                self.tokens.append(self.read_string())
            elif self.peek().isalpha() or self.peek() == '_':
                self.tokens.append(self.read_name())
            else:
                self.tokens.append(self.read_operator())
        
        self.tokens.append(Token(TokenType.EOF, None, self.line))
        return self.tokens
    
    def peek(self, offset: int = 0) -> str:
        pos = self.pos + offset
        return self.source[pos] if pos < len(self.source) else '\0'
    
    def advance(self) -> str:
        ch = self.peek()
        self.pos += 1
        if ch == '\n':
            self.line += 1
        return ch
    
    def skip_whitespace(self):
        while self.peek() in ' \t\n\r':
            self.advance()
    
    def skip_comment(self):
        self.advance() 
        self.advance() 
        if self.peek() == '[' and self.peek(1) == '[':
            self.advance()
            self.advance()
            while not (self.peek() == ']' and self.peek(1) == ']'):
                if self.peek() == '\0':
                    break
                self.advance()
            if self.peek() == ']':
                self.advance()
                self.advance()
        else:
            while self.peek() != '\n' and self.peek() != '\0':
                self.advance()
    
    def read_number(self) -> Token:
        start = self.pos
        while self.peek().isdigit() or self.peek() == '.':
            self.advance()
        if self.peek() in 'eE':
            self.advance()
            if self.peek() in '+-':
                self.advance()
            while self.peek().isdigit():
                self.advance()
        value = float(self.source[start:self.pos])
        return Token(TokenType.NUMBER, value, self.line)
    
    def read_string(self) -> Token:
        quote = self.advance()
        start = self.pos
        chars = []
        while self.peek() != quote and self.peek() != '\0':
            if self.peek() == '\\':
                self.advance()
                ch = self.advance()
                escape_map = {'n': '\n', 't': '\t', 'r': '\r', '\\': '\\', '"': '"', "'": "'"}
                chars.append(escape_map.get(ch, ch))
            else:
                chars.append(self.advance())
        self.advance()
        return Token(TokenType.STRING, ''.join(chars), self.line)
    
    def read_name(self) -> Token:
        start = self.pos
        while self.peek().isalnum() or self.peek() == '_':
            self.advance()
        name = self.source[start:self.pos]
        token_type = KEYWORDS.get(name, TokenType.NAME)
        return Token(token_type, name, self.line)
    
    def read_operator(self) -> Token:
        ch = self.peek()
        line = self.line
        
        if ch == '+':
            self.advance()
            return Token(TokenType.PLUS, '+', line)
        elif ch == '-':
            self.advance()
            return Token(TokenType.MINUS, '-', line)
        elif ch == '*':
            self.advance()
            return Token(TokenType.STAR, '*', line)
        elif ch == '/':
            self.advance()
            return Token(TokenType.SLASH, '/', line)
        elif ch == '%':
            self.advance()
            return Token(TokenType.PERCENT, '%', line)
        elif ch == '^':
            self.advance()
            return Token(TokenType.CARET, '^', line)
        elif ch == '(':
            self.advance()
            return Token(TokenType.LPAREN, '(', line)
        elif ch == ')':
            self.advance()
            return Token(TokenType.RPAREN, ')', line)
        elif ch == '{':
            self.advance()
            return Token(TokenType.LBRACE, '{', line)
        elif ch == '}':
            self.advance()
            return Token(TokenType.RBRACE, '}', line)
        elif ch == '[':
            self.advance()
            return Token(TokenType.LBRACKET, '[', line)
        elif ch == ']':
            self.advance()
            return Token(TokenType.RBRACKET, ']', line)
        elif ch == ',':
            self.advance()
            return Token(TokenType.COMMA, ',', line)
        elif ch == ';':
            self.advance()
            return Token(TokenType.SEMICOLON, ';', line)
        elif ch == '=':
            self.advance()
            if self.peek() == '=':
                self.advance()
                return Token(TokenType.EQUAL_EQUAL, '==', line)
            return Token(TokenType.EQUALS, '=', line)
        elif ch == '~':
            self.advance()
            if self.peek() == '=':
                self.advance()
                return Token(TokenType.NOT_EQUAL, '~=', line)
        elif ch == '<':
            self.advance()
            if self.peek() == '=':
                self.advance()
                return Token(TokenType.LESS_EQUAL, '<=', line)
            return Token(TokenType.LESS, '<', line)
        elif ch == '>':
            self.advance()
            if self.peek() == '=':
                self.advance()
                return Token(TokenType.GREATER_EQUAL, '>=', line)
            return Token(TokenType.GREATER, '>', line)
        elif ch == '.':
            self.advance()
            if self.peek() == '.':
                self.advance()
                return Token(TokenType.CONCAT, '..', line)
            return Token(TokenType.DOT, '.', line)
        
        self.advance()
        return Token(TokenType.EOF, None, line)

class Parser:   
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos = 0
    
    def parse(self) -> BlockNode:
        statements = []
        while not self.check(TokenType.EOF):
            stmt = self.statement()
            if stmt:
                statements.append(stmt)
        return BlockNode(statements)
    
    def peek(self, offset: int = 0) -> Token:
        pos = self.pos + offset
        return self.tokens[pos] if pos < len(self.tokens) else self.tokens[-1]
    
    def advance(self) -> Token:
        token = self.peek()
        self.pos += 1
        return token
    
    def check(self, *types: TokenType) -> bool:
        return self.peek().type in types
    
    def match(self, *types: TokenType) -> bool:
        if self.check(*types):
            self.advance()
            return True
        return False
    
    def expect(self, token_type: TokenType) -> Token:
        if self.check(token_type):
            return self.advance()
        raise SyntaxError(f"Expected {token_type}, got {self.peek().type} at line {self.peek().line}")
    
    def statement(self) -> Optional[ASTNode]:
        # Local variable declaration
        if self.match(TokenType.LOCAL):
            names = [self.expect(TokenType.NAME).value]
            while self.match(TokenType.COMMA):
                names.append(self.expect(TokenType.NAME).value)
            
            values = []
            if self.match(TokenType.EQUALS):
                values.append(self.expression())
                while self.match(TokenType.COMMA):
                    values.append(self.expression())
            
            self.match(TokenType.SEMICOLON)
            return LocalNode(names, values)
        
        # Return statement
        if self.match(TokenType.RETURN):
            values = []
            if not self.check(TokenType.END, TokenType.EOF, TokenType.SEMICOLON):
                values.append(self.expression())
                while self.match(TokenType.COMMA):
                    values.append(self.expression())
            self.match(TokenType.SEMICOLON)
            return ReturnNode(values)
        
        # If statement
        if self.match(TokenType.IF):
            condition = self.expression()
            self.expect(TokenType.THEN)
            then_block = self.block()
            
            else_block = None
            if self.match(TokenType.ELSE):
                else_block = self.block()
            
            self.expect(TokenType.END)
            return IfNode(condition, then_block, else_block)
        
        # While loop
        if self.match(TokenType.WHILE):
            condition = self.expression()
            self.expect(TokenType.DO)
            block = self.block()
            self.expect(TokenType.END)
            return WhileNode(condition, block)
        
        # For loop
        if self.match(TokenType.FOR):
            var = self.expect(TokenType.NAME).value
            self.expect(TokenType.EQUALS)
            start = self.expression()
            self.expect(TokenType.COMMA)
            end = self.expression()
            
            step = None
            if self.match(TokenType.COMMA):
                step = self.expression()
            
            self.expect(TokenType.DO)
            block = self.block()
            self.expect(TokenType.END)
            return ForNode(var, start, end, step, block)
        
        # Assignment or function call
        expr = self.expression()
        
        # Check for assignment
        if self.check(TokenType.EQUALS):
            targets = []
            if isinstance(expr, NameNode):
                targets.append(expr.name)
            else:
                raise SyntaxError("Invalid assignment target")
            
            while self.match(TokenType.COMMA):
                name_expr = self.primary()
                if isinstance(name_expr, NameNode):
                    targets.append(name_expr.name)
            
            self.expect(TokenType.EQUALS)
            values = [self.expression()]
            while self.match(TokenType.COMMA):
                values.append(self.expression())
            
            self.match(TokenType.SEMICOLON)
            return AssignNode(targets, values)
        
        self.match(TokenType.SEMICOLON)
        return expr
    
    def block(self) -> BlockNode:
        statements = []
        while not self.check(TokenType.END, TokenType.ELSE, TokenType.ELSEIF, TokenType.UNTIL, TokenType.EOF):
            stmt = self.statement()
            if stmt:
                statements.append(stmt)
        return BlockNode(statements)
    
    def expression(self) -> ASTNode:
        return self.or_expr()
    
    def or_expr(self) -> ASTNode:
        left = self.and_expr()
        while self.match(TokenType.OR):
            right = self.and_expr()
            left = BinOpNode('or', left, right)
        return left
    
    def and_expr(self) -> ASTNode:
        left = self.comparison()
        while self.match(TokenType.AND):
            right = self.comparison()
            left = BinOpNode('and', left, right)
        return left
    
    def comparison(self) -> ASTNode:
        left = self.concat()
        
        if self.match(TokenType.EQUAL_EQUAL):
            right = self.concat()
            return BinOpNode('==', left, right)
        elif self.match(TokenType.NOT_EQUAL):
            right = self.concat()
            return BinOpNode('~=', left, right)
        elif self.match(TokenType.LESS):
            right = self.concat()
            return BinOpNode('<', left, right)
        elif self.match(TokenType.LESS_EQUAL):
            right = self.concat()
            return BinOpNode('<=', left, right)
        elif self.match(TokenType.GREATER):
            right = self.concat()
            return BinOpNode('>', left, right)
        elif self.match(TokenType.GREATER_EQUAL):
            right = self.concat()
            return BinOpNode('>=', left, right)
        
        return left
    
    def concat(self) -> ASTNode:
        left = self.additive()
        while self.match(TokenType.CONCAT):
            right = self.additive()
            left = BinOpNode('..', left, right)
        return left
    
    def additive(self) -> ASTNode:
        left = self.multiplicative()
        while True:
            if self.match(TokenType.PLUS):
                right = self.multiplicative()
                left = BinOpNode('+', left, right)
            elif self.match(TokenType.MINUS):
                right = self.multiplicative()
                left = BinOpNode('-', left, right)
            else:
                break
        return left
    
    def multiplicative(self) -> ASTNode:
        left = self.unary()
        while True:
            if self.match(TokenType.STAR):
                right = self.unary()
                left = BinOpNode('*', left, right)
            elif self.match(TokenType.SLASH):
                right = self.unary()
                left = BinOpNode('/', left, right)
            elif self.match(TokenType.PERCENT):
                right = self.unary()
                left = BinOpNode('%', left, right)
            else:
                break
        return left
    
    def unary(self) -> ASTNode:
        if self.match(TokenType.MINUS):
            return UnaryOpNode('-', self.unary())
        elif self.match(TokenType.NOT):
            return UnaryOpNode('not', self.unary())
        return self.power()
    
    def power(self) -> ASTNode:
        left = self.postfix()
        if self.match(TokenType.CARET):
            right = self.power()  # Right associative
            return BinOpNode('^', left, right)
        return left
    
    def postfix(self) -> ASTNode:
        expr = self.primary()
        
        while True:
            if self.match(TokenType.LPAREN):
                args = []
                if not self.check(TokenType.RPAREN):
                    args.append(self.expression())
                    while self.match(TokenType.COMMA):
                        args.append(self.expression())
                self.expect(TokenType.RPAREN)
                expr = CallNode(expr, args)
            else:
                break
        
        return expr
    
    def primary(self) -> ASTNode:
        if self.match(TokenType.NUMBER):
            return NumberNode(self.tokens[self.pos - 1].value)
        
        if self.match(TokenType.STRING):
            return StringNode(self.tokens[self.pos - 1].value)
        
        if self.match(TokenType.TRUE):
            return BoolNode(True)
        
        if self.match(TokenType.FALSE):
            return BoolNode(False)
        
        if self.match(TokenType.NIL):
            return NilNode()
        
        if self.match(TokenType.NAME):
            return NameNode(self.tokens[self.pos - 1].value)
        
        if self.match(TokenType.LPAREN):
            expr = self.expression()
            self.expect(TokenType.RPAREN)
            return expr
        
        raise SyntaxError(f"Unexpected token: {self.peek().type} at line {self.peek().line}")

@dataclass
class Constant:
    type: int  # 0=nil, 1=bool, 3=number, 4=string
    value: Any

@dataclass
class Instruction:
    opcode: Op
    a: int = 0
    b: int = 0
    c: int = 0
    bx: int = 0

class CodeGenerator:
    def __init__(self):
        self.instructions: List[Instruction] = []
        self.constants: List[Constant] = []
        self.locals: Dict[str, int] = {}
        self.next_register = 0
        self.max_stack = 2
    
    def allocate_register(self) -> int:
        reg = self.next_register
        self.next_register += 1
        self.max_stack = max(self.max_stack, self.next_register)
        return reg
    
    def free_register(self, reg: int):
        if reg == self.next_register - 1:
            self.next_register -= 1
    
    def add_constant(self, type: int, value: Any) -> int:
        for i, const in enumerate(self.constants):
            if const.type == type and const.value == value:
                return i
        self.constants.append(Constant(type, value))
        return len(self.constants) - 1
    
    def emit(self, opcode: Op, a: int = 0, b: int = 0, c: int = 0, bx: int = 0):
        self.instructions.append(Instruction(opcode, a, b, c, bx))
    
    def generate(self, node: ASTNode) -> Optional[int]:
        if isinstance(node, NumberNode):
            reg = self.allocate_register()
            const_idx = self.add_constant(3, node.value)
            self.emit(Op.LOADK, a=reg, bx=const_idx)
            return reg
        
        elif isinstance(node, StringNode):
            reg = self.allocate_register()
            const_idx = self.add_constant(4, node.value)
            self.emit(Op.LOADK, a=reg, bx=const_idx)
            return reg
        
        elif isinstance(node, NilNode):
            reg = self.allocate_register()
            self.emit(Op.LOADNIL, a=reg, b=reg)
            return reg
        
        elif isinstance(node, BoolNode):
            reg = self.allocate_register()
            self.emit(Op.LOADBOOL, a=reg, b=1 if node.value else 0, c=0)
            return reg
        
        elif isinstance(node, NameNode):
            if node.name in self.locals:
                return self.locals[node.name]
            
            reg = self.allocate_register()
            const_idx = self.add_constant(4, node.name)
            self.emit(Op.GETGLOBAL, a=reg, bx=const_idx)
            return reg
        
        elif isinstance(node, BinOpNode):
            left_reg = self.generate(node.left)
            right_reg = self.generate(node.right)
            result_reg = self.allocate_register()
            
            op_map = {
                '+': Op.ADD, '-': Op.SUB, '*': Op.MUL,
                '/': Op.DIV, '%': Op.MOD, '^': Op.POW,
                '..': Op.CONCAT,
            }
            
            if node.op in op_map:
                self.emit(op_map[node.op], a=result_reg, b=left_reg, c=right_reg)
            
            self.free_register(right_reg)
            self.free_register(left_reg)
            return result_reg
        
        elif isinstance(node, UnaryOpNode):
            operand_reg = self.generate(node.operand)
            result_reg = self.allocate_register()
            
            if node.op == '-':
                self.emit(Op.UNM, a=result_reg, b=operand_reg)
            elif node.op == 'not':
                self.emit(Op.NOT, a=result_reg, b=operand_reg)
            
            self.free_register(operand_reg)
            return result_reg
        
        elif isinstance(node, CallNode):
            func_reg = self.generate(node.func)
            
            arg_regs = []
            for arg in node.args:
                arg_reg = self.generate(arg)
                arg_regs.append(arg_reg)
            
            # CALL: R(A)(R(A+1), ..., R(A+B-1))
            # B = number of arguments + 1
            # C = number of return values + 1 (1 = 0 results, 2 = 1 result)
            self.emit(Op.CALL, a=func_reg, b=len(node.args) + 1, c=1)
            
            for reg in reversed(arg_regs):
                self.free_register(reg)
            
            return None
        
        elif isinstance(node, LocalNode):
            for i, name in enumerate(node.names):
                reg = self.allocate_register()
                self.locals[name] = reg
                
                if i < len(node.values):
                    value_reg = self.generate(node.values[i])
                    if value_reg != reg:
                        self.emit(Op.MOVE, a=reg, b=value_reg)
                        self.free_register(value_reg)
                else:
                    self.emit(Op.LOADNIL, a=reg, b=reg)
            return None
        
        elif isinstance(node, AssignNode):
            value_regs = []
            for value in node.values:
                value_reg = self.generate(value)
                value_regs.append(value_reg)
            
            for i, target in enumerate(node.targets):
                if target in self.locals:
                    if i < len(value_regs):
                        self.emit(Op.MOVE, a=self.locals[target], b=value_regs[i])
                else:
                    const_idx = self.add_constant(4, target)
                    if i < len(value_regs):
                        self.emit(Op.SETGLOBAL, a=value_regs[i], bx=const_idx)
            
            for reg in reversed(value_regs):
                self.free_register(reg)
            return None
        
        elif isinstance(node, ReturnNode):
            if not node.values:
                self.emit(Op.RETURN, a=0, b=1)
            else:
                first_reg = None
                for i, value in enumerate(node.values):
                    reg = self.generate(value)
                    if i == 0:
                        first_reg = reg
                
                self.emit(Op.RETURN, a=first_reg if first_reg else 0, b=len(node.values) + 1)
            return None
        
        elif isinstance(node, BlockNode):
            for stmt in node.statements:
                self.generate(stmt)
            return None
        
        elif isinstance(node, IfNode):
            cond_reg = self.generate(node.condition)
            
            # TEST instruction: if not (R(A) <=> C) then pc++
            # We want: if cond is false, skip then block
            self.emit(Op.TEST, a=cond_reg, c=0)
            jmp_to_else = len(self.instructions)
            self.emit(Op.JMP, bx=0)  # Placeholder
            
            self.free_register(cond_reg)
            
            self.generate(node.then_block)
            
            if node.else_block:
                jmp_to_end = len(self.instructions)
                self.emit(Op.JMP, bx=0)
                
                else_start = len(self.instructions)
                self.instructions[jmp_to_else].bx = else_start - jmp_to_else - 1
                
                self.generate(node.else_block)
                
                end_pos = len(self.instructions)
                self.instructions[jmp_to_end].bx = end_pos - jmp_to_end - 1
            else:
                end_pos = len(self.instructions)
                self.instructions[jmp_to_else].bx = end_pos - jmp_to_else - 1
            
            return None
        
        elif isinstance(node, WhileNode):
            loop_start = len(self.instructions)
            
            cond_reg = self.generate(node.condition)
            
            # TEST: if condition is false, jump out
            self.emit(Op.TEST, a=cond_reg, c=0)
            jmp_out = len(self.instructions)
            self.emit(Op.JMP, bx=0)
            
            self.free_register(cond_reg)
            
            self.generate(node.block)
            
            loop_end = len(self.instructions)
            self.emit(Op.JMP, bx=loop_start - loop_end - 1)
            
            out_pos = len(self.instructions)
            self.instructions[jmp_out].bx = out_pos - jmp_out - 1
            
            return None
        
        elif isinstance(node, ForNode):
            var_reg = self.allocate_register()
            limit_reg = self.allocate_register()
            step_reg = self.allocate_register()
            
            old_local = self.locals.get(node.var)
            self.locals[node.var] = var_reg
            
            start_val = self.generate(node.start)
            self.emit(Op.MOVE, a=var_reg, b=start_val)
            self.free_register(start_val)
            
            limit_val = self.generate(node.end)
            self.emit(Op.MOVE, a=limit_reg, b=limit_val)
            self.free_register(limit_val)
            
            if node.step:
                step_val = self.generate(node.step)
                self.emit(Op.MOVE, a=step_reg, b=step_val)
                self.free_register(step_val)
            else:
                const_idx = self.add_constant(3, 1.0)
                self.emit(Op.LOADK, a=step_reg, bx=const_idx)
            
            forprep_pos = len(self.instructions)
            self.emit(Op.FORPREP, a=var_reg, bx=0)
            
            loop_start = len(self.instructions)
            self.generate(node.block)
            
            forloop_pos = len(self.instructions)
            self.emit(Op.FORLOOP, a=var_reg, bx=loop_start - forloop_pos - 1)
            
            self.instructions[forprep_pos].bx = forloop_pos - forprep_pos - 1
            
            if old_local is not None:
                self.locals[node.var] = old_local
            else:
                del self.locals[node.var]
            
            self.free_register(step_reg)
            self.free_register(limit_reg)
            self.free_register(var_reg)
            
            return None
        
        return None

class Lua51Compiler:
    def __init__(self):
        pass
    
    def compile(self, source: str, output_base: str) -> bool:
        try:
            # Lexical analysis
            lexer = Lexer(source)
            tokens = lexer.tokenize()
            
            # Parsing
            parser = Parser(tokens)
            ast = parser.parse()
            
            # Code generation
            codegen = CodeGenerator()
            codegen.generate(ast)
            
            if not codegen.instructions or codegen.instructions[-1].opcode != Op.RETURN:
                codegen.emit(Op.RETURN, a=0, b=1)
            
            bytecode = self.write_bytecode(codegen)
            luac_path = output_base + ".luac"
            
            with open(luac_path, 'wb') as f:
                f.write(bytecode)
            
            # .lua VM file
            lua_path = output_base + "-vm.lua"
            self.write_lua_vm_with_bytecode(bytecode, lua_path)
            
            print(f"✓ Compiled successfully:")
            print(f"  ├─ {luac_path} (bytecode)")
            print(f"  └─ {lua_path} (Lua VM)")
            print(f"     ├─ {len(codegen.instructions)} instructions")
            print(f"     ├─ {len(codegen.constants)} constants")
            print(f"     └─ Max stack: {codegen.max_stack}")
            
            return True
            
        except Exception as e:
            print(f"✗ Compilation error: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def write_lua_vm_with_bytecode(self, bytecode: bytes, output_path: str):
        escape_str = ''.join(f'\\{b}' for b in bytecode)
        
        vm_code = f'''-- WIP LuaVM

local bytecode_str = "{escape_str}"

-- Convert string to byte array
local bytecode = {{}}
for i = 1, #bytecode_str do
    bytecode[i] = string.byte(bytecode_str, i)
end

-- Bytecode reader
local Reader = {{}}
Reader.__index = Reader

function Reader.new(data)
    local self = setmetatable({{}}, Reader)
    self.data = data
    self.pos = 1
    return self
end

function Reader:read_byte()
    local b = self.data[self.pos]
    self.pos = self.pos + 1
    return b
end

function Reader:read_u32()
    local a = self:read_byte()
    local b = self:read_byte()
    local c = self:read_byte()
    local d = self:read_byte()
    return a + b * 256 + c * 65536 + d * 16777216
end

function Reader:read_u64()
    local low = self:read_u32()
    local high = self:read_u32()
    return low + high * 4294967296
end

function Reader:read_number()
    local bytes = {{}}
    for i = 1, 8 do
        bytes[i] = self:read_byte()
    end
    -- IEEE 754 double precision conversion
    local sign = (bytes[8] >= 128) and -1 or 1
    local exponent = (bytes[8] % 128) * 16 + math.floor(bytes[7] / 16)
    local mantissa = ((bytes[7] % 16) * 281474976710656 +
                     bytes[6] * 1099511627776 +
                     bytes[5] * 4294967296 +
                     bytes[4] * 16777216 +
                     bytes[3] * 65536 +
                     bytes[2] * 256 +
                     bytes[1])
    
    if exponent == 0 then
        if mantissa == 0 then
            return sign * 0
        else
            return sign * math.ldexp(mantissa / 4503599627370496, -1022)
        end
    elseif exponent == 2047 then
        return (mantissa == 0) and (sign * math.huge) or (0/0)
    else
        return sign * math.ldexp(1 + mantissa / 4503599627370496, exponent - 1023)
    end
end

function Reader:read_string()
    local len = self:read_u64()
    if len == 0 then return nil end
    
    local chars = {{}}
    for i = 1, len - 1 do
        chars[i] = string.char(self:read_byte())
    end
    self:read_byte() -- null terminator
    return table.concat(chars)
end

-- Parse bytecode header and function
function parse_bytecode(data)
    local r = Reader.new(data)
    
    -- Verify header
    local sig = {{r:read_byte(), r:read_byte(), r:read_byte(), r:read_byte()}}
    if sig[1] ~= 27 or sig[2] ~= 76 or sig[3] ~= 117 or sig[4] ~= 97 then
        error("Invalid Lua bytecode signature")
    end
    
    local version = r:read_byte()
    local format = r:read_byte()
    local endian = r:read_byte()
    local sizeof_int = r:read_byte()
    local sizeof_size_t = r:read_byte()
    local sizeof_instruction = r:read_byte()
    local sizeof_number = r:read_byte()
    local integral = r:read_byte()
    
    -- Parse function
    local function parse_function()
        local source = r:read_string()
        local line_defined = r:read_u32()
        local last_line_defined = r:read_u32()
        local nups = r:read_byte()
        local numparams = r:read_byte()
        local is_vararg = r:read_byte()
        local maxstacksize = r:read_byte()
        
        -- Read instructions
        local code_size = r:read_u32()
        local code = {{}}
        for i = 1, code_size do
            code[i] = r:read_u32()
        end
        
        -- Read constants
        local const_size = r:read_u32()
        local constants = {{}}
        for i = 1, const_size do
            local t = r:read_byte()
            if t == 0 then
                constants[i] = nil
            elseif t == 1 then
                constants[i] = (r:read_byte() ~= 0)
            elseif t == 3 then
                constants[i] = r:read_number()
            elseif t == 4 then
                constants[i] = r:read_string()
            end
        end
        
        -- Skip prototypes
        local proto_size = r:read_u32()
        
        -- Skip debug info
        local lineinfo_size = r:read_u32()
        for i = 1, lineinfo_size do
            r:read_u32()
        end
        
        local locvars_size = r:read_u32()
        for i = 1, locvars_size do
            r:read_string()
            r:read_u32()
            r:read_u32()
        end
        
        local upvalue_size = r:read_u32()
        for i = 1, upvalue_size do
            r:read_string()
        end
        
        return {{
            code = code,
            constants = constants,
            maxstacksize = maxstacksize
        }}
    end
    
    return parse_function()
end

-- Opcodes
local OP = {{
    MOVE=0, LOADK=1, LOADBOOL=2, LOADNIL=3, GETUPVAL=4,
    GETGLOBAL=5, GETTABLE=6, SETGLOBAL=7, SETUPVAL=8, SETTABLE=9,
    NEWTABLE=10, SELF=11, ADD=12, SUB=13, MUL=14, DIV=15,
    MOD=16, POW=17, UNM=18, NOT=19, LEN=20, CONCAT=21, JMP=22,
    EQ=23, LT=24, LE=25, TEST=26, TESTSET=27, CALL=28,
    TAILCALL=29, RETURN=30, FORLOOP=31, FORPREP=32, TFORLOOP=33,
    SETLIST=34, CLOSE=35, CLOSURE=36, VARARG=37
}}

-- Decode instruction
local function decode_instruction(instr)
    local opcode = instr % 64
    local a = math.floor(instr / 64) % 256
    local c = math.floor(instr / 16384) % 512
    local b = math.floor(instr / 8388608) % 512
    local bx = math.floor(instr / 16384) % 262144
    return opcode, a, b, c, bx
end

-- Execute bytecode
local function execute(func)
    local stack = {{}}
    for i = 1, func.maxstacksize do
        stack[i] = nil
    end
    
    local pc = 1
    local globals = _G
    
    -- Helper to get register or constant
    local function RK(x)
        if x >= 256 then
            return func.constants[x - 255]
        else
            return stack[x + 1]
        end
    end
    
    -- Main execution loop
    while pc <= #func.code do
        local instr = func.code[pc]
        local opcode, a, b, c, bx = decode_instruction(instr)
        
        if opcode == OP.MOVE then
            stack[a + 1] = stack[b + 1]
            
        elseif opcode == OP.LOADK then
            stack[a + 1] = func.constants[bx + 1]
            
        elseif opcode == OP.LOADBOOL then
            stack[a + 1] = (b ~= 0)
            if c ~= 0 then pc = pc + 1 end
            
        elseif opcode == OP.LOADNIL then
            for i = a, b do
                stack[i + 1] = nil
            end
            
        elseif opcode == OP.GETGLOBAL then
            local name = func.constants[bx + 1]
            stack[a + 1] = globals[name]
            
        elseif opcode == OP.SETGLOBAL then
            local name = func.constants[bx + 1]
            globals[name] = stack[a + 1]
            
        elseif opcode == OP.ADD then
            stack[a + 1] = RK(b) + RK(c)
            
        elseif opcode == OP.SUB then
            stack[a + 1] = RK(b) - RK(c)
            
        elseif opcode == OP.MUL then
            stack[a + 1] = RK(b) * RK(c)
            
        elseif opcode == OP.DIV then
            stack[a + 1] = RK(b) / RK(c)
            
        elseif opcode == OP.MOD then
            stack[a + 1] = RK(b) % RK(c)
            
        elseif opcode == OP.POW then
            stack[a + 1] = RK(b) ^ RK(c)
            
        elseif opcode == OP.UNM then
            stack[a + 1] = -stack[b + 1]
            
        elseif opcode == OP.NOT then
            stack[a + 1] = not stack[b + 1]
            
        elseif opcode == OP.CONCAT then
            local result = ""
            for i = b, c do
                result = result .. tostring(stack[i + 1])
            end
            stack[a + 1] = result
            
        elseif opcode == OP.JMP then
            -- Handle signed offset
            local offset = bx
            if offset >= 131072 then offset = offset - 262144 end
            pc = pc + offset
            
        elseif opcode == OP.EQ then
            if (RK(b) == RK(c)) ~= (a ~= 0) then
                pc = pc + 1
            end
            
        elseif opcode == OP.LT then
            if (RK(b) < RK(c)) ~= (a ~= 0) then
                pc = pc + 1
            end
            
        elseif opcode == OP.LE then
            if (RK(b) <= RK(c)) ~= (a ~= 0) then
                pc = pc + 1
            end
            
        elseif opcode == OP.TEST then
            local val = stack[a + 1]
            local truthy = (val ~= nil and val ~= false)
            if truthy ~= (c ~= 0) then
                pc = pc + 1
            end
            
        elseif opcode == OP.CALL then
            local func_val = stack[a + 1]
            local args = {{}}
            if b > 1 then
                for i = 1, b - 1 do
                    args[i] = stack[a + i + 1]
                end
            end
            
            local results = {{func_val(table.unpack(args))}}
            
            if c > 0 then
                for i = 1, c - 1 do
                    stack[a + i] = results[i]
                end
            end
            
        elseif opcode == OP.RETURN then
            if b == 1 then
                return
            elseif b == 2 then
                return stack[a + 1]
            else
                local results = {{}}
                for i = 1, b - 1 do
                    results[i] = stack[a + i]
                end
                return table.unpack(results)
            end
            
        elseif opcode == OP.FORPREP then
            local init = stack[a + 1]
            local limit = stack[a + 2]
            local step = stack[a + 3]
            stack[a + 1] = init - step
            
            local offset = bx
            if offset >= 131072 then offset = offset - 262144 end
            pc = pc + offset
            
        elseif opcode == OP.FORLOOP then
            local idx = stack[a + 1]
            local limit = stack[a + 2]
            local step = stack[a + 3]
            idx = idx + step
            stack[a + 1] = idx
            
            local continue = (step > 0 and idx <= limit) or (step <= 0 and idx >= limit)
            if continue then
                stack[a + 4] = idx
                local offset = bx
                if offset >= 131072 then offset = offset - 262144 end
                pc = pc + offset
            end
        end
        
        pc = pc + 1
    end
end

-- Parse and execute
local func = parse_bytecode(bytecode)
return execute(func)
'''
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(vm_code)
    
    def write_bytecode(self, codegen: CodeGenerator) -> bytes:
        bytecode = bytearray()
        bytecode.extend(self.write_header())            # Header
        bytecode.extend(self.write_function(codegen))   # Main function
        
        return bytes(bytecode)
    
    def write_header(self) -> bytes:
        header = bytearray()
        header.extend(LUA_SIGNATURE)        # Signature
        header.append(LUA_VERSION)          # Version
        header.append(LUA_FORMAT)           # Format
        header.append(0x01)                 # Endianness (1 = little)
        header.append(0x04)                 # sizeof(int)
        header.append(0x08)                 # sizeof(size_t)
        header.append(0x04)                 # sizeof(Instruction)
        header.append(0x08)                 # sizeof(lua_Number)
        header.append(0x00)                 # Integral flag (0 = floating point)
        
        return bytes(header)
    
    def write_function(self, codegen: CodeGenerator) -> bytes:
        func = bytearray()
        func.extend(self.write_string("@script.lua"))           # Source name
        func.extend(struct.pack('<I', 0))                       # Line defined
        func.extend(struct.pack('<I', 0))                       # Last line defined
        func.append(0x00)                                       # Number of upvalues
        func.append(0x00)                                       # Number of parameters
        func.append(0x02)                                       # Is vararg (2 = VARARG_HASARG)
        func.append(codegen.max_stack)                          # Max stack size
        func.extend(self.write_code(codegen.instructions))      # Code
        func.extend(self.write_constants(codegen.constants))    # Constants
        func.extend(struct.pack('<I', 0))                       # Function prototypes (none)
        func.extend(self.write_debug(codegen))                  # Debug info
        
        return bytes(func)
    
    def write_string(self, s: str) -> bytes:
        if not s:
            return struct.pack('<Q', 0)
        
        s_bytes = s.encode('utf-8')
        length = len(s_bytes) + 1
        return struct.pack('<Q', length) + s_bytes + b'\x00'
    
    def write_code(self, instructions: List[Instruction]) -> bytes:
        code = bytearray()
        
        code.extend(struct.pack('<I', len(instructions)))
        
        for instr in instructions:
            encoded = self.encode_instruction(instr)
            code.extend(struct.pack('<I', encoded))
        
        return bytes(code)
    
    def encode_instruction(self, instr: Instruction) -> int:
        # Format: opcode(6) | A(8) | C(9) | B(9) or opcode(6) | A(8) | Bx(18)
        
        if instr.bx > 0:
            # iABx format
            return int(instr.opcode) | (instr.a << 6) | (instr.bx << 14)
        else:
            # iABC format
            return int(instr.opcode) | (instr.a << 6) | (instr.c << 14) | (instr.b << 23)
    
    def write_constants(self, constants: List[Constant]) -> bytes:
        const_data = bytearray()
        
        const_data.extend(struct.pack('<I', len(constants)))
        
        for const in constants:
            const_data.append(const.type)
            
            if const.type == 0:  # nil
                pass
            elif const.type == 1:  # boolean
                const_data.append(1 if const.value else 0)
            elif const.type == 3:  # number
                const_data.extend(struct.pack('<d', const.value))
            elif const.type == 4:  # string
                const_data.extend(self.write_string(const.value))
        
        return bytes(const_data)
    
    def write_debug(self, codegen: CodeGenerator) -> bytes:
        debug = bytearray()
        
        # Line info (one per instruction)
        debug.extend(struct.pack('<I', len(codegen.instructions)))
        for _ in codegen.instructions:
            debug.extend(struct.pack('<I', 0))
        
        # Local variables
        debug.extend(struct.pack('<I', 0))
        
        # Upvalue names
        debug.extend(struct.pack('<I', 0))
        
        return bytes(debug)


def main():
    if len(sys.argv) < 2:
        print("Custom Lua 5.1 Bytecode Compiler - Pure Bytecode VM")
        print("="*60)
        print("\nUsage: python lua_compiler.py <input.lua>")
        print("\nOutputs:")
        print("  • <input>.luac - Binary bytecode file")
        print("  • <input>-vm.lua  - Standalone VM with embedded bytecode")
        print("\nThe -vm.lua file interprets bytecode directly (no load())")
        print("\nExample:")
        print("  python lua_compiler.py script.lua")
        print("  lua script-vm.lua")
        print("\nThis compiler supports:")
        print("  • Variables (local and global)")
        print("  • Arithmetic operations (+, -, *, /, %, ^)")
        print("  • String concatenation (..)")
        print("  • Comparisons (==, ~=, <, >, <=, >=)")
        print("  • Logic (and, or, not)")
        print("  • Control flow (if/else, while, for)")
        print("  • Function calls")
        print("  • Return statements")
        print("="*60)
        sys.exit(1)
    
    input_file = sys.argv[1]
    input_path = Path(input_file)
    
    if not input_path.exists():
        print(f"✗ Error: File '{input_file}' not found")
        sys.exit(1)
    
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            source = f.read()
    except Exception as e:
        print(f"✗ Error reading file: {e}")
        sys.exit(1)
    
    output_base = input_path.stem
    compiler = Lua51Compiler()
    
    print(f"\n{'='*60}")
    print(f"Compiling: {input_file}")
    print(f"{'='*60}\n")
    
    success = compiler.compile(source, output_base)
    
    print(f"\n{'='*60}\n")
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()